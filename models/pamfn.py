import os.path as osp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.temporal_cue import (
    TEMPORAL_CUE_MODES,
    TemporalCueModule,
)


def _torch_load(path):
    """Load the original pickled branch models on old and new PyTorch."""
    try:
        value = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, nn.Module):
        for module in value.modules():
            if isinstance(module, nn.GELU) and not hasattr(
                    module, "approximate"):
                module.approximate = "none"
    return value


def smart_fn(fn, feat_list, func_list=False):
    if not func_list:
        return [fn(value) for value in feat_list]
    return [fn[index](value) for index, value in enumerate(feat_list)]


class BaseConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(dim, dim, 3, 1, 1),
            nn.BatchNorm1d(dim),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(dim, dim, 3, 1, 1),
            nn.BatchNorm1d(dim),
            nn.GELU(),
        )

    def forward(self, value):
        return value + self.conv2(self.conv1(value))


class BaseModel(nn.Module):
    def __init__(self, in_dim, model_dim, drop_rate, modality="V"):
        super().__init__()
        self.modality = modality
        self.embedding = nn.Sequential(
            nn.Conv1d(in_dim, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Conv1d(512, model_dim, 1),
            nn.BatchNorm1d(model_dim),
            nn.ReLU(True),
            nn.Dropout(0.3),
        )
        self.stage1 = BaseConvBlock(model_dim)
        self.stage2 = BaseConvBlock(model_dim)
        self.stage3 = BaseConvBlock(model_dim)
        self.pool = nn.AvgPool1d(2, 2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Conv1d(model_dim, 1, 1),
            nn.Sigmoid(),
        )
        self.mse = nn.MSELoss()

    def forward(self, feats):
        value = feats[self.modality]
        if value.ndim == 4:
            value = value.mean(dim=2)
        value = value.permute(0, 2, 1).contiguous()
        value = self.embedding(value)

        stage1 = self.pool(self.stage1(value))
        stage2 = self.pool(self.stage2(stage1))
        stage3 = self.gap(self.stage3(stage2))
        score = self.fc(stage3).squeeze(dim=2)
        return score, {"feats": [value, stage1, stage2, stage3]}

    def call_loss(self, prediction, label, **kwargs):
        del kwargs
        return self.mse(prediction.squeeze(), label.squeeze())


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, model_dim, dropout=0.1):
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.linear_layers = nn.ModuleList(
            [nn.Linear(model_dim, model_dim) for _ in range(3)]
        )
        self.drop = nn.Dropout(dropout)
        # Kept for exact compatibility with the official state dict.
        self.norm = nn.LayerNorm(model_dim)

    def self_attention(
            self, query, key, value, mask=None, dropout=None):
        scores = (
            -torch.matmul(query, key.transpose(-2, -1))
            / np.sqrt(query.size(-1))
        )
        if mask is not None:
            mask = mask.unsqueeze(dim=1).repeat(
                1, self.num_heads, 1, 1
            )
            scores = scores + mask
        attention = torch.softmax(scores, dim=-1)
        if dropout is not None:
            attention = dropout(attention)
        return torch.matmul(attention, value), attention

    def forward(
            self, input_query, input_key, input_value, mask=None,
            return_attention=False):
        batch_size = input_value.size(0)
        query, key, value = [
            layer(tensor).view(
                batch_size, -1, self.num_heads, self.head_dim
            ).transpose(1, 2)
            for layer, tensor in zip(
                self.linear_layers,
                (input_query, input_key, input_value),
            )
        ]
        value, attention = self.self_attention(
            query, key, value, mask=mask, dropout=self.drop
        )
        output = value.transpose(1, 2).contiguous().view(
            batch_size, -1, self.num_heads * self.head_dim
        )
        if return_attention:
            return output, attention
        return output


class MSFusion(nn.Module):
    def __init__(self, dim, num_heads=1, dropout=0.1):
        super().__init__()
        self.fusion_s = MultiHeadAttention(
            num_heads=num_heads, model_dim=dim, dropout=dropout
        )
        self.proj = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
        )

    def forward(self, single_feats, combined_feat):
        batch_size, channels, steps = combined_feat.shape
        query = self.proj(combined_feat).permute(
            0, 2, 1
        ).contiguous().view(batch_size * steps, 1, channels)
        single_feats = torch.stack(single_feats, dim=2)
        single_feats = single_feats.permute(
            0, 3, 2, 1
        ).contiguous().view(
            batch_size * steps, single_feats.shape[2], channels
        )
        fused = self.fusion_s(
            query, single_feats, single_feats
        )
        return fused.view(
            batch_size, steps, 1, channels
        ).squeeze(2).permute(0, 2, 1).contiguous()


class CMFusion(nn.Module):
    def __init__(self, dim, kind_count, num_heads=1,
                 gap=False, dropout=0.1):
        super().__init__()
        self.K = kind_count
        self.proj1 = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, 1),
                nn.BatchNorm1d(dim),
                nn.ReLU(True),
                nn.Conv1d(dim, kind_count, 1),
            )
            for _ in range(3)
        ])
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, 3, 1, 1),
                nn.BatchNorm1d(dim),
                nn.ReLU(True),
                nn.Conv1d(dim, dim, 3, 1, 1),
                nn.BatchNorm1d(dim),
                nn.ReLU(True),
            )
            for _ in range(kind_count)
        ])
        self.pool = (
            nn.AdaptiveAvgPool1d(1)
            if gap else nn.AvgPool1d(2, 2)
        )
        self.fusion_f = MultiHeadAttention(
            num_heads=num_heads, model_dim=dim, dropout=dropout
        )
        self.proj2 = nn.Sequential(
            nn.Conv1d(2 * dim, dim, 1),
        )
        self.policy = nn.Sequential(
            nn.Conv1d(3 * dim, kind_count, 1),
        )

    def gen_mask(self, fusion_kind):
        batch_size, kinds, steps = fusion_kind.shape
        mask = torch.zeros_like(fusion_kind)
        index = torch.arange(
            kinds, device=fusion_kind.device
        ).repeat(batch_size, 1, 1).permute(0, 2, 1).repeat(
            1, 1, steps
        )
        position_mask = index > torch.mul(
            fusion_kind, index
        ).sum(dim=1, keepdim=True)
        mask[position_mask] = -1e9
        return mask + fusion_kind - fusion_kind.detach()

    def gen_fusion_kind(self, feats, tau):
        logit = self.pool(self.policy(torch.cat(feats, dim=1)))
        fusion_kind = F.gumbel_softmax(
            logit, tau, hard=True, dim=1
        )
        return fusion_kind, self.gen_mask(fusion_kind)

    def forward(
            self, feats, combined_feat, single_fused, tau,
            return_temporal_contribution=False):
        batch_size = combined_feat.shape[0]
        attention = torch.softmax(
            torch.stack(smart_fn(self.proj1, feats, True), dim=1),
            dim=1,
        )
        attention = [
            value for value in attention.split(1, dim=2)
        ]
        fused_feats = [
            torch.mul(value, torch.stack(feats, dim=1)).sum(dim=1)
            for value in attention
        ]
        prepool_candidates = [
            self.ffn[index](value) + value
            for index, value in enumerate(fused_feats)
        ]
        fused_feats = torch.stack([
            self.pool(value) for value in prepool_candidates
        ], dim=2)
        steps = fused_feats.shape[3]
        channels = fused_feats.shape[1]
        fused_feats = fused_feats.permute(
            0, 3, 2, 1
        ).contiguous().view(
            batch_size * steps, fused_feats.shape[2], channels
        )

        query = self.proj2(torch.cat(
            [combined_feat, single_fused], dim=1
        ))
        query = -query.permute(
            0, 2, 1
        ).contiguous().view(batch_size * steps, 1, channels)
        fusion_kind, mask = self.gen_fusion_kind(feats, tau)
        mask = mask.permute(0, 2, 1).contiguous().view(
            batch_size * steps, 1, mask.shape[1]
        )
        attention = None
        if return_temporal_contribution:
            if not isinstance(self.pool, nn.AdaptiveAvgPool1d):
                raise ValueError(
                    "temporal contribution requires Stage3 GAP"
                )
            fused_feats, attention = self.fusion_f(
                query, fused_feats, fused_feats, mask=mask,
                return_attention=True,
            )
        else:
            fused_feats = self.fusion_f(
                query, fused_feats, fused_feats, mask=mask
            )
        fused_feats = fused_feats.view(
            batch_size, steps, 1, channels
        ).squeeze(2).permute(0, 2, 1).contiguous()
        if not return_temporal_contribution:
            return fused_feats, fusion_kind

        if steps != 1:
            raise RuntimeError(
                "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                f"expected one global query, got {steps}"
            )
        candidates = torch.stack(prepool_candidates, dim=2)
        # [B,D,K,T] -> [B,T,K,D], using the exact value projection
        # owned by the global attention from this forward.
        temporal_values = candidates.permute(0, 3, 2, 1)
        temporal_values = self.fusion_f.linear_layers[2](
            temporal_values
        )
        temporal_values = temporal_values.view(
            batch_size,
            temporal_values.shape[1],
            temporal_values.shape[2],
            self.fusion_f.num_heads,
            self.fusion_f.head_dim,
        ).permute(0, 3, 1, 2, 4)
        global_attention = attention.view(
            batch_size,
            steps,
            self.fusion_f.num_heads,
            1,
            attention.shape[-1],
        )[:, 0]
        cross_temporal = (
            temporal_values
            * global_attention.squeeze(2)[:, :, None, :, None]
        ).sum(dim=3)
        cross_temporal = cross_temporal.permute(
            0, 2, 1, 3
        ).contiguous().view(
            batch_size, candidates.shape[-1], channels
        ).permute(0, 2, 1).contiguous()
        raw_cross_error = (
            cross_temporal.mean(dim=2) - fused_feats.squeeze(2)
        ).abs().max()
        return fused_feats, fusion_kind, {
            "prepool_candidates": candidates,
            "global_attention": global_attention,
            "cross_temporal": cross_temporal,
            "raw_cross_reconstruction_max_error": raw_cross_error,
        }


class FusionBlock(nn.Module):
    def __init__(self, dim, kind_count, ms_heads, cm_heads, gap=False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(dim * 3, dim, 3, 1, 1),
            nn.BatchNorm1d(dim),
            nn.ReLU(True),
            nn.Conv1d(dim, dim, 3, 1, 1),
            nn.BatchNorm1d(dim),
            nn.ReLU(True),
        )
        self.short_cut = nn.Sequential(
            nn.Conv1d(dim * 3, dim, 1),
            nn.BatchNorm1d(dim),
            nn.ReLU(True),
        )
        self.s_fusion = MSFusion(dim, ms_heads)
        self.f_fusion = CMFusion(
            dim, kind_count, cm_heads, gap
        )

    def forward(
            self, combined, feats, single_feats, tau,
            return_temporal_contribution=False):
        combined = self.conv(combined) + self.short_cut(combined)
        single_fused = self.s_fusion(single_feats, combined)
        cross_result = self.f_fusion(
            feats,
            combined,
            single_fused,
            tau,
            return_temporal_contribution=(
                return_temporal_contribution
            ),
        )
        if return_temporal_contribution:
            cross_fused, action, temporal_info = cross_result
        else:
            cross_fused, action = cross_result
        global_source = torch.cat(
            [combined, single_fused, cross_fused], dim=1
        )
        if not return_temporal_contribution:
            return global_source, action
        temporal_steps = temporal_info["cross_temporal"].shape[2]
        if combined.shape[2] != 1 or single_fused.shape[2] != 1:
            raise RuntimeError(
                "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                "non-global Stage3 prefix"
            )
        temporal_source = torch.cat([
            combined.expand(-1, -1, temporal_steps),
            single_fused.expand(-1, -1, temporal_steps),
            temporal_info["cross_temporal"],
        ], dim=1)
        temporal_info["stage3_temporal_source"] = temporal_source
        temporal_info["stage3_global_source"] = global_source
        return global_source, action, temporal_info


class PAMFN(nn.Module):
    """Official PAMFN plus optional training-only auxiliary objectives."""

    def __init__(
            self, model_dim, fc_drop, fc_r, feat_drop, K,
            ms_heads, cm_heads, ckpt_dir, rgb_ckpt_name,
            flow_ckpt_name, audio_ckpt_name, dataset_name,
            shared_rank_weight=0.0, shared_rank_margin=0.02,
            shared_rank_temperature=0.05, shared_list_weight=0.0,
            shared_list_margin=0.02, shared_list_temperature=0.05,
            ordinal_grade_weight=0.0,
            ordinal_prototype_weight=0.0,
            ordinal_quality_thresholds=(),
            ordinal_num_grades=4,
            ordinal_prototype_dim=128,
            ordinal_prototype_temperature=0.1,
            ordinal_prototype_order_margin=0.1,
            ordinal_prototype_order_scale=0.1,
            temporal_cue_mode="none",
            temporal_cue_hidden_dim=128):
        super().__init__()
        for name, value in (
                ("shared_rank_weight", shared_rank_weight),
                ("shared_rank_margin", shared_rank_margin),
                ("shared_list_weight", shared_list_weight),
                ("shared_list_margin", shared_list_margin),
                ("ordinal_grade_weight", ordinal_grade_weight),
                ("ordinal_prototype_weight",
                 ordinal_prototype_weight),
                ("ordinal_prototype_order_margin",
                 ordinal_prototype_order_margin),
                ("ordinal_prototype_order_scale",
                 ordinal_prototype_order_scale)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(shared_rank_temperature) or (
                shared_rank_temperature <= 0):
            raise ValueError(
                "shared_rank_temperature must be finite and positive"
            )
        if not np.isfinite(shared_list_temperature) or (
                shared_list_temperature <= 0):
            raise ValueError(
                "shared_list_temperature must be finite and positive"
            )
        if ordinal_prototype_dim < 1:
            raise ValueError(
                "ordinal_prototype_dim must be positive"
            )
        if ordinal_num_grades < 2:
            raise ValueError(
                "ordinal_num_grades must be at least 2"
            )
        if not np.isfinite(ordinal_prototype_temperature) or (
                ordinal_prototype_temperature <= 0):
            raise ValueError(
                "ordinal_prototype_temperature must be finite and "
                "positive"
            )
        if temporal_cue_mode not in TEMPORAL_CUE_MODES:
            raise ValueError(
                f"unsupported temporal_cue_mode: {temporal_cue_mode}"
            )
        if temporal_cue_hidden_dim < 1:
            raise ValueError("temporal_cue_hidden_dim must be positive")
        active_objectives = sum(
            value > 0
            for value in (
                shared_rank_weight,
                shared_list_weight,
                ordinal_grade_weight,
                ordinal_prototype_weight,
            )
        )
        if active_objectives > 1:
            raise ValueError(
                "pairwise, List-wise, grade-head, and prototype "
                "supervision are mutually exclusive"
            )
        if temporal_cue_mode in ("dense", "sparse") and (
                active_objectives > 0):
            raise ValueError(
                "dense/sparse cues require the official MSE objective"
            )
        if temporal_cue_mode in (
                "ordered_sparse_unguided",
                "ordered_quality_sparse",
        ) and ordinal_prototype_weight <= 0:
            raise ValueError(
                "ordered temporal cues require ordered prototypes"
            )
        if ordinal_grade_weight > 0 or ordinal_prototype_weight > 0:
            thresholds = np.asarray(
                ordinal_quality_thresholds, dtype=np.float64
            )
            if (
                    thresholds.shape != (ordinal_num_grades - 1,)
                    or not np.isfinite(thresholds).all()
                    or not np.all(thresholds[:-1] < thresholds[1:])):
                raise ValueError(
                    "ordinal_quality_thresholds must contain "
                    "ordinal_num_grades - 1 finite increasing values"
                )

        self.shared_rank_weight = float(shared_rank_weight)
        self.shared_rank_margin = float(shared_rank_margin)
        self.shared_rank_temperature = float(
            shared_rank_temperature
        )
        self.shared_list_weight = float(shared_list_weight)
        self.shared_list_margin = float(shared_list_margin)
        self.shared_list_temperature = float(
            shared_list_temperature
        )
        self.ordinal_grade_weight = float(ordinal_grade_weight)
        self.ordinal_prototype_weight = float(
            ordinal_prototype_weight
        )
        self.ordinal_num_grades = int(ordinal_num_grades)
        self.ordinal_prototype_temperature = float(
            ordinal_prototype_temperature
        )
        self.ordinal_prototype_order_margin = float(
            ordinal_prototype_order_margin
        )
        self.ordinal_prototype_order_scale = float(
            ordinal_prototype_order_scale
        )
        self.temporal_cue_mode = temporal_cue_mode
        self.temporal_cue_guidance_scale = 1.0
        self.model_r = _torch_load(osp.join(
            ckpt_dir,
            f"{dataset_name}_rgb_{rgb_ckpt_name}.pth",
        ))
        self.model_f = _torch_load(osp.join(
            ckpt_dir,
            f"{dataset_name}_flow_{flow_ckpt_name}.pth",
        ))
        self.model_a = _torch_load(osp.join(
            ckpt_dir,
            f"{dataset_name}_audio_{audio_ckpt_name}.pth",
        ))

        self.c = nn.Parameter(
            torch.zeros(model_dim * 3), requires_grad=False
        )
        self.stage1 = FusionBlock(
            model_dim, K, ms_heads, cm_heads
        )
        self.stage2 = FusionBlock(
            model_dim, K, ms_heads, cm_heads
        )
        self.stage3 = FusionBlock(
            model_dim, K, ms_heads, cm_heads, True
        )
        self.pool = nn.AvgPool1d(2, 2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(feat_drop)
        self.fc = nn.Sequential(
            nn.Dropout(fc_drop),
            nn.Conv1d(model_dim * 3, model_dim // fc_r, 1),
            nn.BatchNorm1d(model_dim // fc_r),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Conv1d(model_dim // fc_r, 1, 1),
            nn.Sigmoid(),
        )
        self.tau = nn.Parameter(torch.ones([]) * 10)
        self.mse = nn.MSELoss()
        if (
                self.ordinal_grade_weight > 0
                or self.ordinal_prototype_weight > 0):
            self.quality_projector = nn.Linear(
                model_dim * 3, ordinal_prototype_dim
            )
            self.register_buffer(
                "ordinal_thresholds",
                torch.tensor(
                    ordinal_quality_thresholds,
                    dtype=torch.float32,
                ),
            )
        if self.ordinal_grade_weight > 0:
            self.quality_classifier = nn.Linear(
                ordinal_prototype_dim,
                self.ordinal_num_grades,
                bias=False,
            )
        if self.ordinal_prototype_weight > 0:
            self.quality_prototypes = nn.Parameter(
                torch.empty(
                    self.ordinal_num_grades,
                    ordinal_prototype_dim,
                )
            )
            self.quality_axis = nn.Parameter(
                torch.empty(ordinal_prototype_dim)
            )
            nn.init.normal_(self.quality_prototypes, std=0.02)
            nn.init.normal_(self.quality_axis, std=0.02)
        if self.temporal_cue_mode != "none":
            # Cue initialization must not change the legacy PAMFN RNG path.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20260827)
                self.temporal_cue = TemporalCueModule(
                    model_dim * 3,
                    self.temporal_cue_mode,
                    hidden_dim=temporal_cue_hidden_dim,
                )
    @staticmethod
    def _stage2_valid_mask(input_valid_mask):
        mask = input_valid_mask.float().unsqueeze(1)
        mask = F.max_pool1d(mask, kernel_size=2, stride=2)
        mask = F.max_pool1d(mask, kernel_size=2, stride=2)
        return mask.squeeze(1).bool()

    def set_temporal_cue_epoch(self, current_epoch, total_epochs):
        if self.temporal_cue_mode != "ordered_quality_sparse":
            self.temporal_cue_guidance_scale = 0.0
            return
        warmup_epochs = max(1, int(np.ceil(0.1 * total_epochs)))
        self.temporal_cue_guidance_scale = min(
            1.0, float(current_epoch) / warmup_epochs
        )

    def _temporal_valid_mask(
            self, input_feats, temporal_metadata, temporal_source):
        if temporal_metadata is None:
            raise ValueError(
                "temporal_metadata is required for temporal cues"
            )
        input_length = input_feats["V"].shape[1]
        valid_length = torch.as_tensor(
            temporal_metadata["valid_length"],
            device=temporal_source.device,
            dtype=torch.long,
        ).reshape(-1)
        input_length_meta = torch.as_tensor(
            temporal_metadata["input_length"],
            device=temporal_source.device,
            dtype=torch.long,
        ).reshape(-1)
        if not torch.all(input_length_meta == input_length):
            raise ValueError(
                "temporal metadata input_length does not match "
                "the returned feature sequence"
            )
        if torch.any(valid_length < 0) or torch.any(
                valid_length > input_length_meta):
            raise ValueError(
                "temporal metadata valid_length is outside the "
                "returned feature sequence"
            )
        positions = torch.arange(
            input_length, device=temporal_source.device
        ).unsqueeze(0)
        stage2_valid_mask = self._stage2_valid_mask(
            positions < valid_length.unsqueeze(1)
        )
        if stage2_valid_mask.shape[1] != temporal_source.shape[2]:
            raise RuntimeError(
                "STAGE3_TEMPORAL_MASK_MISMATCH: "
                f"mask={stage2_valid_mask.shape[1]} "
                f"source={temporal_source.shape[2]}"
            )
        return stage2_valid_mask

    def _local_quality_coordinate(self, temporal_source):
        local_pre_norm = self.quality_projector(
            temporal_source.transpose(1, 2)
        )
        local_embedding = F.normalize(local_pre_norm, dim=-1)
        axis = F.normalize(self.quality_axis, dim=0)
        prototypes = F.normalize(self.quality_prototypes, dim=1)
        positions = prototypes @ axis
        center = (positions[0] + positions[-1]) / 2
        radius = torch.clamp(
            (positions[-1] - positions[0]) / 2,
            min=1e-3,
        )
        coordinate = torch.tanh(
            (local_embedding @ axis - center) / radius
        )
        return coordinate, local_pre_norm, local_embedding

    def forward(
            self, input_feats, temporal_metadata=None,
            return_temporal_quality_source=False,
            enforce_decomposition_tolerance=True):
        _, feat_r = self.model_r(input_feats)
        _, feat_a = self.model_a(input_feats)
        _, feat_f = self.model_f(input_feats)

        feats = [
            [self.drop(value.detach()) for value in feat_r["feats"]],
            [self.drop(value.detach()) for value in feat_f["feats"]],
            [self.drop(value) for value in feat_a["feats"]],
        ]
        combined = self.c.repeat(
            feats[0][0].shape[0],
            feats[0][0].shape[2] // 2,
            1,
        ).permute(0, 2, 1)

        stage1, action1 = self.stage1(
            combined,
            [value[0] for value in feats],
            [value[1] for value in feats],
            self.tau,
        )
        stage1 = self.pool(stage1)
        stage2, action2 = self.stage2(
            stage1,
            [value[1] for value in feats],
            [value[2] for value in feats],
            self.tau,
        )
        stage2 = self.gap(stage2)
        need_temporal_source = (
            return_temporal_quality_source
            or self.temporal_cue_mode != "none"
        )
        if need_temporal_source:
            stage3, action3, temporal_info = self.stage3(
                stage2,
                [value[2] for value in feats],
                [value[3] for value in feats],
                self.tau,
                return_temporal_contribution=True,
            )
        else:
            stage3, action3 = self.stage3(
                stage2,
                [value[2] for value in feats],
                [value[3] for value in feats],
                self.tau,
            )
        cue_diagnostics = None
        cue_local_pre_norm = None
        if self.temporal_cue_mode != "none":
            temporal_source = temporal_info[
                "stage3_temporal_source"
            ]
            global_source = temporal_info[
                "stage3_global_source"
            ].squeeze(2)
            stage2_valid_mask = self._temporal_valid_mask(
                input_feats,
                temporal_metadata,
                temporal_source,
            )
            quality_coordinate = None
            if self.temporal_cue_mode == "ordered_quality_sparse":
                (
                    quality_coordinate,
                    cue_local_pre_norm,
                    _,
                ) = self._local_quality_coordinate(temporal_source)
            cue_global, cue_diagnostics = self.temporal_cue(
                temporal_source.transpose(1, 2),
                global_source,
                stage2_valid_mask,
                quality_coordinate=quality_coordinate,
                guidance_scale=self.temporal_cue_guidance_scale,
            )
            cue_diagnostics.update({
                "guidance_scale": torch.tensor(
                    self.temporal_cue_guidance_scale,
                    dtype=stage3.dtype,
                    device=stage3.device,
                ),
                "quality_coordinate": (
                    quality_coordinate
                    if quality_coordinate is not None
                    else torch.zeros(
                        stage2_valid_mask.shape,
                        dtype=stage3.dtype,
                        device=stage3.device,
                    )
                ),
            })
            score_source = cue_global.unsqueeze(2)
        else:
            score_source = stage3
        score = self.fc(score_source).squeeze(dim=2)
        info = {"action": [action1, action2, action3]}
        if cue_diagnostics is not None:
            info["temporal_cue_diagnostics"] = cue_diagnostics
        if (
                self.ordinal_grade_weight > 0
                or self.ordinal_prototype_weight > 0):
            global_quality_pre_norm = self.quality_projector(
                stage3.squeeze(dim=2)
            )
            quality_embedding = F.normalize(
                global_quality_pre_norm,
                dim=1,
            )
            info["quality_embedding"] = quality_embedding
            if self.ordinal_grade_weight > 0:
                info["quality_logits"] = self.quality_classifier(
                    quality_embedding
                )
        if return_temporal_quality_source:
            if temporal_metadata is None:
                raise ValueError(
                    "temporal_metadata is required when "
                    "return_temporal_quality_source=True"
                )
            if not hasattr(self, "quality_projector"):
                raise ValueError(
                    "ordered quality projector is required for "
                    "temporal quality decomposition"
                )
            temporal_source = temporal_info[
                "stage3_temporal_source"
            ]
            global_source = temporal_info["stage3_global_source"]
            stage2_valid_mask = self._temporal_valid_mask(
                input_feats,
                temporal_metadata,
                temporal_source,
            )
            source_error = (
                temporal_source.mean(dim=2) - global_source.squeeze(2)
            ).abs().max()
            if not torch.isfinite(source_error):
                raise RuntimeError(
                    "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                    f"{source_error.item():.3e}"
                )
            if enforce_decomposition_tolerance and source_error > 1e-5:
                raise RuntimeError(
                    "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                    f"{source_error.item():.3e}"
                )
            local_quality_pre_norm = (
                cue_local_pre_norm
                if cue_local_pre_norm is not None
                else self.quality_projector(
                    temporal_source.transpose(1, 2)
                )
            )
            projector_error = (
                local_quality_pre_norm.mean(dim=1)
                - global_quality_pre_norm
            ).abs().max()
            if not torch.isfinite(projector_error):
                raise RuntimeError(
                    "QUALITY_PROJECTOR_DECOMPOSITION_MISMATCH: "
                    f"{projector_error.item():.3e}"
                )
            if (
                    enforce_decomposition_tolerance
                    and projector_error > 1e-5):
                raise RuntimeError(
                    "QUALITY_PROJECTOR_DECOMPOSITION_MISMATCH: "
                    f"{projector_error.item():.3e}"
                )
            cross_error = (
                temporal_info["cross_temporal"].mean(dim=2)
                - global_source[:, -temporal_info[
                    "cross_temporal"
                ].shape[1]:, 0]
            ).abs().max()
            if not torch.isfinite(cross_error):
                raise RuntimeError(
                    "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                    f"cross={cross_error.item():.3e}"
                )
            if enforce_decomposition_tolerance and cross_error > 1e-5:
                raise RuntimeError(
                    "STAGE3_CROSS_DECOMPOSITION_MISMATCH: "
                    f"cross={cross_error.item():.3e}"
                )
            info.update({
                "stage3_global_source": global_source.squeeze(2),
                "stage3_temporal_source": temporal_source.transpose(
                    1, 2
                ),
                "stage2_valid_mask": stage2_valid_mask,
                "local_quality_embedding": F.normalize(
                    local_quality_pre_norm, dim=-1
                ),
                "global_quality_pre_norm": global_quality_pre_norm,
                "local_quality_pre_norm": local_quality_pre_norm,
                "source_reconstruction_max_error": source_error,
                "cross_reconstruction_max_error": cross_error,
                "raw_cross_reconstruction_max_error": temporal_info[
                    "raw_cross_reconstruction_max_error"
                ],
                "projector_reconstruction_max_error": (
                    projector_error
                ),
                "raw_projector_reconstruction_max_error": (
                    projector_error
                ),
            })
        return score, info

    def call_loss(self, prediction, label, **kwargs):
        del kwargs
        return self.mse(prediction.squeeze(), label.squeeze())

    def call_training_loss(
            self, prediction, label, **kwargs):
        return self.call_training_loss_components(
            prediction, label, **kwargs
        )["objective"]

    def call_training_loss_components(
            self, prediction, label, quality_embedding=None,
            quality_logits=None, temporal_cue_diagnostics=None,
            **kwargs):
        del kwargs
        prediction = prediction.reshape(-1)
        label = label.reshape(-1)
        score_loss = self.mse(prediction, label)
        components = {
            "score_mse": score_loss,
            "objective": score_loss,
        }
        if temporal_cue_diagnostics is not None:
            for name in (
                    "high_support_ratio",
                    "low_support_ratio",
                    "support_overlap_ratio",
                    "cue_residual_norm",
                    "high_selected_quality",
                    "low_selected_quality",
                    "quality_separation",
                    "guidance_scale"):
                key = name if name.startswith("cue_") else f"cue_{name}"
                components[key] = (
                    temporal_cue_diagnostics[name]
                )
        if self.shared_rank_weight > 0:
            rank_loss = self._pairwise_rank_loss(
                prediction,
                label,
                min_label_gap=self.shared_rank_margin,
                temperature=self.shared_rank_temperature,
            )
            weighted = self.shared_rank_weight * rank_loss
            components.update({
                "rank_loss": rank_loss,
                "weighted_auxiliary": weighted,
                "objective": score_loss + weighted,
            })
            return components
        if self.shared_list_weight > 0:
            list_loss = self._grouped_listmle_loss(
                prediction,
                label,
                tie_range=self.shared_list_margin,
                temperature=self.shared_list_temperature,
            )
            weighted = self.shared_list_weight * list_loss
            components.update({
                "list_loss": list_loss,
                "weighted_auxiliary": weighted,
                "objective": score_loss + weighted,
            })
            return components
        if self.ordinal_grade_weight > 0:
            if quality_logits is None:
                raise ValueError(
                    "quality_logits is required for grade-head loss"
                )
            grade_loss = self._ordinal_grade_loss(
                quality_logits, label
            )
            weighted = self.ordinal_grade_weight * grade_loss
            components.update({
                "grade_classification": grade_loss,
                "weighted_auxiliary": weighted,
                "objective": score_loss + weighted,
            })
            return components
        if self.ordinal_prototype_weight > 0:
            if quality_embedding is None:
                raise ValueError(
                    "quality_embedding is required for prototype loss"
                )
            prototype_loss, order_loss = (
                self._ordinal_prototype_loss_components(
                    quality_embedding,
                    label,
                )
            )
            auxiliary = (
                prototype_loss
                + self.ordinal_prototype_order_scale * order_loss
            )
            weighted = self.ordinal_prototype_weight * auxiliary
            components.update({
                "prototype_classification": prototype_loss,
                "prototype_order": order_loss,
                "weighted_auxiliary": weighted,
                "objective": score_loss + weighted,
            })
            return components
        return components

    def _ordinal_soft_targets(self, target, dtype):
        bins = torch.bucketize(
            target.detach(), self.ordinal_thresholds
        )
        class_ids = torch.arange(
            self.ordinal_thresholds.numel() + 1,
            device=target.device,
        ).unsqueeze(0)
        distance = (class_ids - bins.unsqueeze(1)).abs()
        soft_target = torch.where(
            distance == 0,
            torch.ones_like(distance, dtype=dtype),
            torch.where(
                distance == 1,
                torch.full_like(distance, 0.1, dtype=dtype),
                torch.zeros_like(distance, dtype=dtype),
            ),
        )
        return soft_target / soft_target.sum(
            dim=1, keepdim=True
        )

    def _ordinal_grade_loss(self, logits, target):
        soft_target = self._ordinal_soft_targets(
            target, logits.dtype
        )
        return -(
            soft_target * F.log_softmax(logits, dim=1)
        ).sum(dim=1).mean()

    def _ordinal_prototype_loss_components(
            self, embedding, target):
        prototypes = F.normalize(
            self.quality_prototypes, dim=1
        )
        logits = (
            embedding @ prototypes.transpose(0, 1)
            / self.ordinal_prototype_temperature
        )
        soft_target = self._ordinal_soft_targets(
            target, embedding.dtype
        )
        prototype_loss = -(
            soft_target * F.log_softmax(logits, dim=1)
        ).sum(dim=1).mean()

        axis = F.normalize(self.quality_axis, dim=0)
        positions = prototypes @ axis
        gaps = positions[1:] - positions[:-1]
        order_loss = F.relu(
            self.ordinal_prototype_order_margin - gaps
        ).mean()
        return prototype_loss, order_loss

    def _ordinal_prototype_loss(self, embedding, target):
        prototype_loss, order_loss = (
            self._ordinal_prototype_loss_components(
                embedding,
                target,
            )
        )
        return (
            prototype_loss
            + self.ordinal_prototype_order_scale * order_loss
        )

    def _pairwise_rank_loss(
            self, prediction, target, min_label_gap=1e-8,
            temperature=None):
        if prediction.numel() < 2:
            return prediction.sum() * 0.0
        if temperature is None:
            temperature = self.shared_rank_temperature
        target_difference = target[:, None] - target[None, :]
        prediction_difference = (
            prediction[:, None] - prediction[None, :]
        )
        upper_triangle = torch.triu(
            torch.ones_like(target_difference, dtype=torch.bool),
            diagonal=1,
        )
        valid = upper_triangle & (
            target_difference.abs() > min_label_gap
        )
        if not valid.any():
            return prediction.sum() * 0.0
        direction = target_difference[valid].sign()
        ordered_difference = prediction_difference[valid] * direction
        return F.softplus(
            -ordered_difference / temperature
        ).mean()

    def _grouped_listmle_loss(
            self, prediction, target, tie_range=0.02,
            temperature=None):
        if prediction.numel() < 2:
            return prediction.sum() * 0.0
        if temperature is None:
            temperature = self.shared_list_temperature

        order = torch.argsort(target, descending=True)
        ordered_target = target[order]
        ordered_prediction = prediction[order]
        group_scores = []
        start = 0
        item_count = ordered_target.numel()
        while start < item_count:
            end = start + 1
            while end < item_count and (
                    ordered_target[start] - ordered_target[end]
                    <= tie_range):
                end += 1
            group_scores.append(
                ordered_prediction[start:end].mean()
            )
            start = end

        if len(group_scores) < 2:
            return prediction.sum() * 0.0
        scaled_scores = torch.stack(group_scores) / temperature
        terms = [
            torch.logsumexp(scaled_scores[index:], dim=0)
            - scaled_scores[index]
            for index in range(len(group_scores) - 1)
        ]
        return torch.stack(terms).mean()
