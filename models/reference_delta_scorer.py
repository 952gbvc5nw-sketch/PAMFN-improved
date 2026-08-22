import torch
import torch.nn as nn
import torch.nn.functional as F


SCORE_MODES = (
    "absolute",
    "global_delta",
    "progressive_mixed_delta",
    "progressive_multimodal_delta",
)
DELTA_MODES = SCORE_MODES[1:]
STREAMS = ("rgb", "flow", "audio", "mixed")
DEEP_SUPERVISION_WEIGHTS = (0.25, 0.5, 1.0)


def masked_mean_pool(feature, valid_mask):
    """Pool [B,C,T] without allowing padded steps into the mean."""
    if feature.ndim != 3:
        raise ValueError("stage feature must be [B,C,T]")
    if valid_mask.shape != (feature.shape[0], feature.shape[2]):
        raise ValueError("stage valid mask is not aligned")
    weight = valid_mask.to(device=feature.device, dtype=feature.dtype)
    denominator = weight.sum(dim=1, keepdim=True)
    if torch.any(denominator <= 0):
        raise ValueError("stage pooling received an empty valid sequence")
    return (feature * weight.unsqueeze(1)).sum(dim=2) / denominator


def pool_reference_features(feature_bundle):
    streams = feature_bundle["streams"]
    masks = feature_bundle["valid_masks"]
    if tuple(streams) != STREAMS:
        raise ValueError("reference feature streams are not canonical")
    result = {}
    for stream in STREAMS:
        values = streams[stream]
        if len(values) != 3:
            raise ValueError("reference features require three stages")
        result[stream] = tuple(
            masked_mean_pool(value, mask)
            for value, mask in zip(values, masks)
        )
    return result


def pair_descriptor(query, reference):
    if query.shape != reference.shape or query.ndim != 2:
        raise ValueError("pair vectors must be aligned [B,D]")
    difference = query - reference
    return torch.cat(
        [difference, difference.abs(), query * reference], dim=1
    )


class _PairMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = float(dropout)
        self.output = nn.Linear(hidden_dim, 1)

    def _hidden(self, value):
        return self.activation(self.hidden(self.norm(value)))

    def forward_pair(self, forward_value, reverse_value):
        forward_hidden = self._hidden(forward_value)
        reverse_hidden = self._hidden(reverse_value)
        if self.training and self.dropout > 0:
            keep = torch.empty_like(forward_hidden).bernoulli_(
                1.0 - self.dropout
            ) / (1.0 - self.dropout)
            forward_hidden = forward_hidden * keep
            reverse_hidden = reverse_hidden * keep
        return (
            self.output(forward_hidden).squeeze(1),
            self.output(reverse_hidden).squeeze(1),
        )


class AntiSymmetricComparator(nn.Module):
    def __init__(self, vector_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.network = _PairMLP(
            3 * int(vector_dim), int(hidden_dim), dropout
        )

    def forward(self, query, reference):
        forward_value = pair_descriptor(query, reference)
        reverse_value = pair_descriptor(reference, query)
        forward_score, reverse_score = self.network.forward_pair(
            forward_value, reverse_value
        )
        return 0.5 * (forward_score - reverse_score)


class MultimodalStageComparator(nn.Module):
    def __init__(
            self, stream_dims, stream_pair_dim=64,
            hidden_dim=128, dropout=0.3):
        super().__init__()
        if tuple(stream_dims) != STREAMS:
            raise ValueError("stream dimensions are not canonical")
        self.projectors = nn.ModuleDict({
            stream: nn.Sequential(
                nn.LayerNorm(3 * int(stream_dims[stream])),
                nn.Linear(
                    3 * int(stream_dims[stream]), int(stream_pair_dim)
                ),
                nn.GELU(),
            )
            for stream in STREAMS
        })
        self.network = _PairMLP(
            len(STREAMS) * int(stream_pair_dim),
            int(hidden_dim),
            dropout,
        )

    def forward(self, query, reference, stage):
        forward_parts = []
        reverse_parts = []
        for stream in STREAMS:
            query_value = query[stream][stage]
            reference_value = reference[stream][stage]
            projector = self.projectors[stream]
            forward_parts.append(projector(pair_descriptor(
                query_value, reference_value
            )))
            reverse_parts.append(projector(pair_descriptor(
                reference_value, query_value
            )))
        forward_score, reverse_score = self.network.forward_pair(
            torch.cat(forward_parts, dim=1),
            torch.cat(reverse_parts, dim=1),
        )
        return 0.5 * (forward_score - reverse_score)


class ReferenceDeltaScorer(nn.Module):
    def __init__(
            self, score_mode, model_dim, dropout,
            delta_hidden_dim=128, stream_pair_dim=64):
        super().__init__()
        if score_mode not in DELTA_MODES:
            raise ValueError("reference scorer requires a delta score mode")
        if delta_hidden_dim != 128:
            raise ValueError("delta_hidden_dim is frozen at 128")
        if stream_pair_dim != 64:
            raise ValueError("stream_pair_dim is frozen at 64")
        self.score_mode = score_mode
        self.model_dim = int(model_dim)
        mixed_dim = 3 * self.model_dim
        if score_mode == "global_delta":
            self.comparators = nn.ModuleList([
                AntiSymmetricComparator(
                    mixed_dim, delta_hidden_dim, dropout
                )
            ])
        elif score_mode == "progressive_mixed_delta":
            self.comparators = nn.ModuleList([
                AntiSymmetricComparator(
                    mixed_dim, delta_hidden_dim, dropout
                )
                for _ in range(3)
            ])
        else:
            dimensions = {
                "rgb": self.model_dim,
                "flow": self.model_dim,
                "audio": self.model_dim,
                "mixed": mixed_dim,
            }
            self.comparators = nn.ModuleList([
                MultimodalStageComparator(
                    dimensions,
                    stream_pair_dim=stream_pair_dim,
                    hidden_dim=delta_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(3)
            ])

    def forward(self, query, reference):
        if self.score_mode == "global_delta":
            correction = self.comparators[0](
                query["mixed"][2], reference["mixed"][2]
            )
            stage_predictions = (torch.tanh(correction),)
        else:
            corrections = []
            for stage, comparator in enumerate(self.comparators):
                if self.score_mode == "progressive_mixed_delta":
                    correction = comparator(
                        query["mixed"][stage],
                        reference["mixed"][stage],
                    )
                else:
                    correction = comparator(query, reference, stage)
                corrections.append(correction)
            cumulative = torch.stack(corrections, dim=1).cumsum(dim=1)
            stage_predictions = tuple(
                torch.tanh(cumulative[:, stage]) for stage in range(3)
            )
        return {
            "delta": stage_predictions[-1],
            "stage_deltas": stage_predictions,
        }

    def loss(self, result, target_delta):
        target_delta = target_delta.reshape(-1)
        if torch.any(target_delta < -1) or torch.any(target_delta > 1):
            raise ValueError("target delta must lie in [-1,1]")
        losses = tuple(
            F.mse_loss(value.reshape(-1), target_delta)
            for value in result["stage_deltas"]
        )
        if self.score_mode == "global_delta":
            objective = losses[0]
        else:
            objective = sum(
                weight * loss
                for weight, loss in zip(
                    DEEP_SUPERVISION_WEIGHTS, losses
                )
            ) / sum(DEEP_SUPERVISION_WEIGHTS)
        return {"objective": objective, "stage_losses": losses}

