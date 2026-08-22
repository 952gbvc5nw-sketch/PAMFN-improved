import math

import torch
import torch.nn as nn
import torch.nn.functional as F


SCORER_MODES = (
    "segment_mean", "weighted_segment", "fusion_state",
)

FSTES_EVAL_MODES = (
    "full", "branch_off", "uniform_weight", "zero_fusion_state",
    "temporal_shuffle_state", "cross_video_shuffle_state",
)


def _masked_softmax(logits, valid_mask):
    if logits.ndim != 2 or valid_mask.shape != logits.shape:
        raise ValueError("weight logits and valid_mask must be [B,T]")
    valid_mask = valid_mask.to(dtype=torch.bool, device=logits.device)
    if torch.any(valid_mask.sum(dim=1) == 0):
        raise ValueError("temporal scorer received an all-empty valid mask")
    masked = logits.masked_fill(~valid_mask, -torch.finfo(logits.dtype).max)
    weights = torch.softmax(masked, dim=1)
    return weights.masked_fill(~valid_mask, 0.0)


def fusion_state_bundle(policy_probs, fusion_modal_weights, eps=1e-8):
    if policy_probs.ndim != 3:
        raise ValueError("policy_probs must be [B,T,K]")
    if fusion_modal_weights.ndim != 4:
        raise ValueError("fusion_modal_weights must be [B,T,K,3]")
    if policy_probs.shape[:3] != fusion_modal_weights.shape[:3]:
        raise ValueError("policy and FusionNet state are not aligned")
    if fusion_modal_weights.shape[3] != 3:
        raise ValueError("fusion modal weights must contain RGB/Flow/Audio")
    if not torch.allclose(
            policy_probs.sum(dim=2),
            torch.ones_like(policy_probs[:, :, 0]),
            rtol=1e-4, atol=1e-5):
        raise ValueError("policy probabilities must sum to one")
    k = policy_probs.shape[2]
    enabled = torch.flip(
        torch.cumsum(torch.flip(policy_probs, dims=(2,)), dim=2),
        dims=(2,),
    )
    normalized_enabled = enabled / enabled.sum(dim=2, keepdim=True).clamp_min(eps)
    expected_modal = (
        normalized_enabled.unsqueeze(3) * fusion_modal_weights
    ).sum(dim=2)
    expected_modal = expected_modal / expected_modal.sum(
        dim=2, keepdim=True
    ).clamp_min(eps)
    classes = torch.arange(
        1, k + 1, device=policy_probs.device, dtype=policy_probs.dtype
    )
    expected_enabled_ratio = (
        policy_probs * classes.view(1, 1, -1)
    ).sum(dim=2, keepdim=True) / float(k)
    policy_entropy = -(
        policy_probs * torch.log(policy_probs.clamp_min(eps))
    ).sum(dim=2, keepdim=True)
    if k > 1:
        policy_entropy = policy_entropy / math.log(k)
    modality_entropy = -(
        expected_modal * torch.log(expected_modal.clamp_min(eps))
    ).sum(dim=2, keepdim=True) / math.log(3)
    state = torch.cat((
        policy_probs,
        expected_enabled_ratio,
        policy_entropy,
        expected_modal,
        modality_entropy,
    ), dim=2)
    return state, {
        "expected_enabled_ratio": expected_enabled_ratio.squeeze(2),
        "normalized_policy_entropy": policy_entropy.squeeze(2),
        "expected_modality_weights": expected_modal,
        "normalized_modality_entropy": modality_entropy.squeeze(2),
        "fusion_enable_probabilities": enabled,
    }


class _ScalarHead(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, value):
        return self.layers(value).squeeze(2)


class TemporalEvidenceScorer(nn.Module):
    def __init__(
            self, feature_dim, mode, fusion_kind_count,
            hidden_dim=64, initial_beta=0.1):
        super().__init__()
        if mode not in SCORER_MODES:
            raise ValueError("unknown temporal scorer mode: " + str(mode))
        if hidden_dim != 64:
            raise ValueError("the frozen scorer hidden dimension is 64")
        if not 0 < initial_beta < 1:
            raise ValueError("initial beta must be between zero and one")
        self.mode = mode
        self.feature_dim = int(feature_dim)
        self.fusion_kind_count = int(fusion_kind_count)
        self.evidence_head = _ScalarHead(feature_dim, hidden_dim)
        if mode == "weighted_segment":
            self.weight_head = _ScalarHead(feature_dim, hidden_dim)
        elif mode == "fusion_state":
            state_dim = self.fusion_kind_count + 6
            self.feature_projection = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Linear(feature_dim, hidden_dim),
            )
            self.state_projection = nn.Sequential(
                nn.LayerNorm(state_dim),
                nn.Linear(state_dim, hidden_dim),
            )
            self.weight_output = nn.Linear(hidden_dim, 1)
        raw_beta = math.log(initial_beta / (1.0 - initial_beta))
        self.raw_beta = nn.Parameter(torch.tensor(raw_beta, dtype=torch.float32))

    @property
    def beta(self):
        return torch.sigmoid(self.raw_beta)

    def forward(
            self, temporal_feature, valid_mask, global_logit,
            policy_probs=None, fusion_modal_weights=None,
            return_counterfactual_cache=False):
        if temporal_feature.ndim != 3:
            raise ValueError("temporal_feature must be [B,T,D]")
        if valid_mask.shape != temporal_feature.shape[:2]:
            raise ValueError("valid_mask is not aligned to temporal_feature")
        if global_logit.reshape(-1).shape[0] != temporal_feature.shape[0]:
            raise ValueError("global_logit batch size mismatch")
        valid_mask = valid_mask.to(
            device=temporal_feature.device, dtype=torch.bool
        )
        evidence = torch.tanh(self.evidence_head(temporal_feature))
        if self.mode == "segment_mean":
            logits = torch.zeros_like(evidence)
            weights = _masked_softmax(logits, valid_mask)
            state_diagnostics = {}
        elif self.mode == "weighted_segment":
            logits = self.weight_head(temporal_feature)
            weights = _masked_softmax(logits, valid_mask)
            state_diagnostics = {}
        else:
            if policy_probs is None or fusion_modal_weights is None:
                raise ValueError("fusion_state mode requires aligned state")
            state, state_diagnostics = fusion_state_bundle(
                policy_probs, fusion_modal_weights
            )
            state = state.detach()
            logits = self._fusion_weight_logits(
                temporal_feature, state, use_state=True
            )
            weights = _masked_softmax(logits, valid_mask)
        residual = (weights * evidence).sum(dim=1)
        global_logit = global_logit.reshape(-1)
        final_logit = global_logit + self.beta * residual
        diagnostics = {
            "weights": weights,
            "valid_mask": valid_mask,
            "local_evidence": evidence,
            "temporal_residual": residual,
            "global_logit": global_logit,
            "final_logit": final_logit,
            "beta": self.beta.expand_as(global_logit),
        }
        diagnostics.update(state_diagnostics)
        if return_counterfactual_cache:
            if self.mode != "fusion_state":
                raise RuntimeError(
                    "counterfactual cache requires fusion_state mode"
                )
            diagnostics.update({
                "counterfactual_temporal_feature": (
                    temporal_feature.detach()
                ),
                "counterfactual_fusion_state": state.detach(),
            })
        return final_logit, diagnostics

    def _fusion_weight_logits(
            self, temporal_feature, fusion_state, use_state=True):
        feature_projection = self.feature_projection(temporal_feature)
        if use_state:
            state_projection = self.state_projection(fusion_state.detach())
        else:
            state_projection = torch.zeros_like(feature_projection)
        return self.weight_output(
            F.gelu(feature_projection + state_projection)
        ).squeeze(2)

    def counterfactual_from_cache(
            self, temporal_feature, valid_mask, global_logit,
            local_evidence, fusion_state, eval_mode):
        """Apply an inference-only intervention to one trained checkpoint."""
        if self.training:
            raise RuntimeError(
                "FSTES counterfactual modes are evaluation-only"
            )
        if self.mode != "fusion_state":
            raise RuntimeError(
                "FSTES counterfactuals require a fusion_state checkpoint"
            )
        if eval_mode not in FSTES_EVAL_MODES:
            raise ValueError("unknown fstes_eval_mode: " + str(eval_mode))
        valid_mask = valid_mask.to(
            device=temporal_feature.device, dtype=torch.bool
        )
        if eval_mode == "branch_off":
            weights = _masked_softmax(
                self._fusion_weight_logits(
                    temporal_feature, fusion_state, use_state=True
                ),
                valid_mask,
            )
            temporal_residual = torch.zeros(
                temporal_feature.shape[0],
                device=temporal_feature.device,
                dtype=temporal_feature.dtype,
            )
            final_logit = global_logit.reshape(-1)
        else:
            if eval_mode == "uniform_weight":
                weight_logits = torch.zeros_like(local_evidence)
            elif eval_mode == "zero_fusion_state":
                weight_logits = self._fusion_weight_logits(
                    temporal_feature, fusion_state, use_state=False
                )
            else:
                weight_logits = self._fusion_weight_logits(
                    temporal_feature, fusion_state, use_state=True
                )
            weights = _masked_softmax(weight_logits, valid_mask)
            temporal_residual = (weights * local_evidence).sum(dim=1)
            final_logit = (
                global_logit.reshape(-1)
                + self.beta * temporal_residual
            )
        return final_logit, {
            "weights": weights,
            "temporal_residual": temporal_residual,
            "final_logit": final_logit,
        }
