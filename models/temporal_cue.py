import torch
import torch.nn as nn
import torch.nn.functional as F


TEMPORAL_CUE_MODES = (
    "none",
    "dense",
    "sparse",
    "ordered_sparse_unguided",
    "ordered_quality_sparse",
)


def _validate_mask(logits, mask):
    if logits.shape != mask.shape:
        raise ValueError(
            "temporal cue logits and mask must have the same shape"
        )
    mask = mask.bool()
    if torch.any(mask.sum(dim=1) == 0):
        raise ValueError(
            "each temporal cue sample must have a valid position"
        )
    return mask


def masked_softmax(logits, mask, dim=1):
    if dim != 1:
        raise ValueError("masked temporal softmax requires dim=1")
    mask = _validate_mask(logits, mask)
    weights = F.softmax(
        logits.masked_fill(~mask, float("-inf")), dim=dim
    )
    weights = weights * mask.to(weights.dtype)
    return weights / weights.sum(dim=dim, keepdim=True)


def masked_sparsemax(logits, mask, dim=1):
    """Sparsemax over valid temporal positions only."""
    if dim != 1:
        raise ValueError("masked temporal sparsemax requires dim=1")
    mask = _validate_mask(logits, mask)
    masked = logits.masked_fill(~mask, float("-inf"))
    shifted = masked - masked.max(dim=dim, keepdim=True)[0]
    sorted_values = torch.sort(
        shifted, dim=dim, descending=True
    )[0]
    cumulative = sorted_values.cumsum(dim)
    ranks = torch.arange(
        1,
        logits.shape[dim] + 1,
        dtype=logits.dtype,
        device=logits.device,
    ).view(1, -1)
    support = 1 + ranks * sorted_values > cumulative
    support_size = support.sum(dim=dim, keepdim=True)
    threshold = (
        cumulative.gather(dim, support_size - 1) - 1
    ) / support_size.to(logits.dtype)
    weights = F.relu(shifted - threshold)
    weights = weights * mask.to(weights.dtype)
    return weights / weights.sum(dim=dim, keepdim=True)


class TemporalCueModule(nn.Module):
    def __init__(self, feature_dim, mode, hidden_dim=128):
        super().__init__()
        if mode not in TEMPORAL_CUE_MODES[1:]:
            raise ValueError(f"unsupported temporal cue mode: {mode}")
        self.mode = mode
        self.feature_dim = int(feature_dim)
        self.content_norm = nn.LayerNorm(feature_dim)
        self.high_content_head = nn.Linear(feature_dim, 1)
        self.low_content_head = nn.Linear(feature_dim, 1)
        self.residual = nn.Sequential(
            nn.LayerNorm(feature_dim * 3),
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(
            self, temporal_source, global_source, valid_mask,
            quality_coordinate=None, guidance_scale=1.0):
        if temporal_source.ndim != 3:
            raise ValueError("temporal_source must have shape [B,T,D]")
        if global_source.shape != (
                temporal_source.shape[0], temporal_source.shape[2]):
            raise ValueError("global_source shape does not match cues")
        if valid_mask.shape != temporal_source.shape[:2]:
            raise ValueError("valid_mask shape does not match cues")

        content = self.content_norm(temporal_source)
        high_logits = self.high_content_head(content).squeeze(-1)
        low_logits = self.low_content_head(content).squeeze(-1)
        coordinate_used = torch.zeros_like(high_logits)
        if self.mode == "ordered_quality_sparse":
            if quality_coordinate is None:
                raise ValueError(
                    "ordered quality sparse cues require q_t"
                )
            coordinate_used = (
                quality_coordinate.detach() * float(guidance_scale)
            )
            high_logits = high_logits + coordinate_used
            low_logits = low_logits - coordinate_used

        weight_fn = (
            masked_softmax
            if self.mode == "dense"
            else masked_sparsemax
        )
        high_weights = weight_fn(high_logits, valid_mask)
        low_weights = weight_fn(low_logits, valid_mask)
        high_cue = torch.sum(
            high_weights.unsqueeze(-1) * temporal_source, dim=1
        )
        low_cue = torch.sum(
            low_weights.unsqueeze(-1) * temporal_source, dim=1
        )
        difference = torch.cat([
            high_cue - global_source,
            low_cue - global_source,
            high_cue - low_cue,
        ], dim=1)
        residual = self.residual(difference)
        final_source = global_source + residual

        valid_count = valid_mask.sum(dim=1).to(temporal_source.dtype)
        high_support = (high_weights > 0).sum(dim=1).to(
            temporal_source.dtype
        ) / valid_count
        low_support = (low_weights > 0).sum(dim=1).to(
            temporal_source.dtype
        ) / valid_count
        overlap = (
            (high_weights > 0) & (low_weights > 0) & valid_mask
        ).sum(dim=1).to(temporal_source.dtype) / valid_count
        if quality_coordinate is None:
            high_quality = torch.zeros(
                (), dtype=temporal_source.dtype,
                device=temporal_source.device,
            )
            low_quality = high_quality
        else:
            detached_quality = quality_coordinate.detach()
            high_quality = torch.sum(
                high_weights * detached_quality, dim=1
            ).mean()
            low_quality = torch.sum(
                low_weights * detached_quality, dim=1
            ).mean()
        diagnostics = {
            "high_weights": high_weights,
            "low_weights": low_weights,
            "quality_coordinate_used": coordinate_used,
            "high_support_ratio": high_support.mean(),
            "low_support_ratio": low_support.mean(),
            "support_overlap_ratio": overlap.mean(),
            "cue_residual_norm": residual.norm(dim=1).mean(),
            "high_selected_quality": high_quality,
            "low_selected_quality": low_quality,
            "quality_separation": high_quality - low_quality,
            "cue_residual": residual,
        }
        return final_source, diagnostics
