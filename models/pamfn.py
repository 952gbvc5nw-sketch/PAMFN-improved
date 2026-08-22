import os.path as osp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def embed_input(self, feats):
        value = feats[self.modality]
        if value.ndim == 4:
            value = value.mean(dim=2)
        value = value.permute(0, 2, 1).contiguous()
        return self.embedding(value)

    def forward(self, feats):
        overrides = feats.get("_embedding_overrides", {})
        value = overrides.get(self.modality)
        if value is None:
            value = self.embed_input(feats)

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

    def forward(self, input_query, input_key, input_value, mask=None):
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
        value, _ = self.self_attention(
            query, key, value, mask=mask, dropout=self.drop
        )
        return value.transpose(1, 2).contiguous().view(
            batch_size, -1, self.num_heads * self.head_dim
        )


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
        return logit, fusion_kind, self.gen_mask(fusion_kind)

    def forward(
            self, feats, combined_feat, single_fused, tau,
            return_state=False):
        batch_size = combined_feat.shape[0]
        attention = torch.softmax(
            torch.stack(smart_fn(self.proj1, feats, True), dim=1),
            dim=1,
        )
        modal_attention = attention
        attention = [
            value for value in attention.split(1, dim=2)
        ]
        fused_feats = [
            torch.mul(value, torch.stack(feats, dim=1)).sum(dim=1)
            for value in attention
        ]
        fused_feats = torch.stack([
            self.pool(self.ffn[index](value) + value)
            for index, value in enumerate(fused_feats)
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
        policy_logit, fusion_kind, mask = self.gen_fusion_kind(feats, tau)
        mask = mask.permute(0, 2, 1).contiguous().view(
            batch_size * steps, 1, mask.shape[1]
        )
        fused_feats = self.fusion_f(
            query, fused_feats, fused_feats, mask=mask
        )
        fused_feats = fused_feats.view(
            batch_size, steps, 1, channels
        ).squeeze(2).permute(0, 2, 1).contiguous()
        if not return_state:
            return fused_feats, fusion_kind
        pooled_modal_weights = self.pool(modal_attention.reshape(
            batch_size,
            modal_attention.shape[1] * modal_attention.shape[2],
            modal_attention.shape[3],
        )).reshape(
            batch_size, modal_attention.shape[1],
            modal_attention.shape[2], -1
        ).permute(0, 3, 2, 1).contiguous()
        return fused_feats, fusion_kind, {
            "policy_logits": policy_logit.permute(0, 2, 1).contiguous(),
            "policy_probs": torch.softmax(
                policy_logit, dim=1
            ).permute(0, 2, 1).contiguous(),
            "fusion_modal_weights": pooled_modal_weights,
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
            return_state=False):
        combined = self.conv(combined) + self.short_cut(combined)
        single_fused = self.s_fusion(single_feats, combined)
        result = self.f_fusion(
            feats, combined, single_fused, tau,
            return_state=return_state,
        )
        if return_state:
            cross_fused, action, state = result
        else:
            cross_fused, action = result
        output = torch.cat(
            [combined, single_fused, cross_fused], dim=1
        )
        return (output, action, state) if return_state else (output, action)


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
            ordinal_coral_weight=0.0,
            ordinal_prototype_weight=0.0,
            ordinal_quality_thresholds=(),
            ordinal_num_grades=4,
            ordinal_prototype_dim=128,
            ordinal_prototype_temperature=0.1,
            ordinal_prototype_order_margin=0.1,
            ordinal_prototype_order_scale=0.1,
            ordinal_prototype_target_mode="discrete",
            ordinal_grade_centers=(),
            quality_embedding_only=False,
            rubric_mode="none", rubric_factor_names=(),
            rubric_normalization_stats=None,
            rubric_factor_weight=0.1, rubric_rule_weight=0.1,
            rubric_rule_available=False, rubric_verified_rule="",
            rubric_total_scale=25.0, rubric_label_schema_hash="",
            rubric_dataset_label_file_hash=None,
            scorer_mode="original", scorer_hidden_dim=64):
        super().__init__()
        for name, value in (
                ("shared_rank_weight", shared_rank_weight),
                ("shared_rank_margin", shared_rank_margin),
                ("shared_list_weight", shared_list_weight),
                ("shared_list_margin", shared_list_margin),
                ("ordinal_grade_weight", ordinal_grade_weight),
                ("ordinal_coral_weight", ordinal_coral_weight),
                ("ordinal_prototype_weight",
                 ordinal_prototype_weight),
                ("ordinal_prototype_order_margin",
                 ordinal_prototype_order_margin),
                ("ordinal_prototype_order_scale",
                 ordinal_prototype_order_scale),
                ("rubric_factor_weight", rubric_factor_weight),
                ("rubric_rule_weight", rubric_rule_weight)):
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
        if ordinal_prototype_target_mode not in (
                "discrete", "continuous"):
            raise ValueError(
                "ordinal_prototype_target_mode must be discrete or "
                "continuous"
            )
        if not np.isfinite(ordinal_prototype_temperature) or (
                ordinal_prototype_temperature <= 0):
            raise ValueError(
                "ordinal_prototype_temperature must be finite and "
                "positive"
            )
        if rubric_mode not in ("none", "factor_aux", "factor_rule"):
            raise ValueError("unknown rubric_mode: {}".format(rubric_mode))
        if scorer_mode not in (
                "original", "segment_mean", "weighted_segment",
                "fusion_state"):
            raise ValueError("unknown scorer_mode: {}".format(scorer_mode))
        if scorer_hidden_dim != 64:
            raise ValueError("the frozen scorer hidden dimension is 64")
        if rubric_mode == "factor_rule" and not rubric_rule_available:
            raise ValueError("factor_rule requires a verified rubric rule")
        if rubric_mode == "factor_rule" and rubric_verified_rule != (
                "total=difficulty+execution-penalty"):
            raise ValueError("factor_rule received an unsupported verified rule")
        if rubric_mode != "none" and rubric_total_scale <= 0:
            raise ValueError("rubric_total_scale must be positive")
        active_objectives = sum(
            value > 0
            for value in (
                shared_rank_weight,
                shared_list_weight,
                ordinal_grade_weight,
                ordinal_coral_weight,
                ordinal_prototype_weight,
                float(rubric_mode != "none"),
            )
        )
        if active_objectives > 1:
            raise ValueError(
                "pairwise, List-wise, grade-head, CORAL, and prototype "
                "supervision and rubric supervision are mutually exclusive"
            )
        if (
                ordinal_grade_weight > 0
                or ordinal_coral_weight > 0
                or ordinal_prototype_weight > 0
                or quality_embedding_only):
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
        if (
                ordinal_prototype_weight > 0
                and ordinal_prototype_target_mode == "continuous"):
            centers = np.asarray(
                ordinal_grade_centers, dtype=np.float64
            )
            if (
                    centers.shape != (ordinal_num_grades,)
                    or not np.isfinite(centers).all()
                    or not np.all(centers[:-1] < centers[1:])):
                raise ValueError(
                    "continuous prototype targets require "
                    "ordinal_num_grades finite increasing grade centers"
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
        self.ordinal_coral_weight = float(ordinal_coral_weight)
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
        self.ordinal_prototype_target_mode = str(
            ordinal_prototype_target_mode
        )
        self.quality_embedding_only = bool(quality_embedding_only)
        self.rubric_mode = str(rubric_mode)
        self.rubric_factor_names = tuple(rubric_factor_names)
        self.rubric_factor_weight = float(rubric_factor_weight)
        self.rubric_rule_weight = float(rubric_rule_weight)
        self.rubric_rule_available = bool(rubric_rule_available)
        self.rubric_verified_rule = str(rubric_verified_rule)
        self.rubric_total_scale = float(rubric_total_scale)
        self.rubric_label_schema_hash = str(rubric_label_schema_hash)
        self.rubric_dataset_label_file_hash = dict(
            rubric_dataset_label_file_hash or {}
        )
        self.scorer_mode = str(scorer_mode)
        self.scorer_hidden_dim = int(scorer_hidden_dim)
        self.counterfactual_diagnostics = False
        # Opt-in only: the original score path and default return structure
        # stay untouched unless the reference-delta pipeline requests stages.
        self.reference_delta_diagnostics = False
        # Opt-in representation-pretraining diagnostics. No parameter or
        # default-output change occurs while this flag is false.
        self.cmsr_diagnostics = False
        # Rubric heads are training-only unless evaluation explicitly asks
        # for factor diagnostics.
        self.rubric_diagnostics = False
        # New CORAL diagnostics are opt-in at evaluation time. The default
        # inference path therefore remains the original score head only.
        self.coral_diagnostics = False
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
        if self.scorer_mode != "original":
            from models.temporal_scorer import TemporalEvidenceScorer
            self.temporal_scorer = TemporalEvidenceScorer(
                feature_dim=model_dim * 3,
                mode=self.scorer_mode,
                fusion_kind_count=K,
                hidden_dim=self.scorer_hidden_dim,
                initial_beta=0.1,
            )
        self.tau = nn.Parameter(torch.ones([]) * 10)
        self.mse = nn.MSELoss()
        if self.rubric_mode != "none":
            from models.rubric_auxiliary import RubricAuxiliary
            self.rubric_auxiliary = RubricAuxiliary(
                model_dim * 3,
                self.rubric_factor_names,
                rubric_normalization_stats or {},
            )
        if (
                self.ordinal_grade_weight > 0
                or self.ordinal_coral_weight > 0
                or self.ordinal_prototype_weight > 0
                or self.quality_embedding_only):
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
        if self.ordinal_coral_weight > 0:
            self.coral_score = nn.Linear(
                ordinal_prototype_dim, 1, bias=False
            )
            self.coral_threshold_base = nn.Parameter(torch.zeros(1))
            self.coral_threshold_deltas = nn.Parameter(
                torch.zeros(self.ordinal_num_grades - 2)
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
            if self.ordinal_prototype_target_mode == "continuous":
                self.register_buffer(
                    "ordinal_grade_centers",
                    torch.tensor(
                        ordinal_grade_centers, dtype=torch.float32
                    ),
                )
    def _global_score_logit(self, stage3):
        value = stage3
        for module in list(self.fc.children())[:-1]:
            value = module(value)
        return value.squeeze(dim=2)

    @staticmethod
    def _scorer_valid_mask(raw_mask, expected_steps):
        if raw_mask is None:
            raise ValueError("temporal scorer requires an explicit valid_mask")
        value = raw_mask.to(dtype=torch.float32).unsqueeze(1)
        value = F.max_pool1d(value, 2, 2)
        value = F.max_pool1d(value, 2, 2).squeeze(1) > 0
        if value.shape[1] != expected_steps:
            raise ValueError(
                "SCORER_STATE_ALIGNMENT_FAIL: valid mask length {} != {}"
                .format(value.shape[1], expected_steps)
            )
        return value

    @staticmethod
    def _reference_stage_masks(raw_mask, expected_steps):
        if raw_mask is None:
            raise ValueError(
                "REFERENCE_DELTA_REQUIRES_VALID_MASK"
            )
        value = raw_mask.to(dtype=torch.float32).unsqueeze(1)
        stage1 = F.max_pool1d(value, 2, 2).squeeze(1) > 0
        stage2 = F.max_pool1d(
            stage1.to(dtype=torch.float32).unsqueeze(1), 2, 2
        ).squeeze(1) > 0
        stage3 = raw_mask.to(dtype=torch.bool).any(
            dim=1, keepdim=True
        )
        masks = (stage1, stage2, stage3)
        actual = tuple(mask.shape[1] for mask in masks)
        expected = tuple(int(value) for value in expected_steps)
        if actual != expected:
            raise ValueError(
                "MULTIMODAL_STAGE_ALIGNMENT_FAIL: mask lengths {} != {}"
                .format(actual, expected)
            )
        return masks

    def forward(self, input_feats):
        _, feat_r = self.model_r(input_feats)
        _, feat_a = self.model_a(input_feats)
        _, feat_f = self.model_f(input_feats)

        representation_pretrain = "_embedding_overrides" in input_feats
        feats = [
            [self.drop(value if representation_pretrain else value.detach())
             for value in feat_r["feats"]],
            [self.drop(value if representation_pretrain else value.detach())
             for value in feat_f["feats"]],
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
        reference_stage1 = stage1
        stage1 = self.pool(stage1)
        if self.scorer_mode == "original":
            stage2, action2 = self.stage2(
                stage1,
                [value[1] for value in feats],
                [value[2] for value in feats],
                self.tau,
            )
            stage2_state = None
        else:
            stage2, action2, stage2_state = self.stage2(
                stage1,
                [value[1] for value in feats],
                [value[2] for value in feats],
                self.tau,
                return_state=True,
            )
        temporal_stage2 = stage2
        reference_stage2 = stage2
        stage2 = self.gap(stage2)
        stage3, action3 = self.stage3(
            stage2,
            [value[2] for value in feats],
            [value[3] for value in feats],
            self.tau,
        )
        reference_stage3 = stage3
        if self.scorer_mode == "original":
            score = self.fc(stage3).squeeze(dim=2)
            scorer_diagnostics = None
        else:
            global_logit = self._global_score_logit(stage3)
            temporal_feature = temporal_stage2.permute(
                0, 2, 1
            ).contiguous()
            valid_mask = self._scorer_valid_mask(
                input_feats.get("valid_mask"),
                temporal_feature.shape[1],
            )
            final_logit, scorer_diagnostics = self.temporal_scorer(
                temporal_feature=temporal_feature,
                valid_mask=valid_mask,
                global_logit=global_logit,
                policy_probs=stage2_state["policy_probs"],
                fusion_modal_weights=stage2_state[
                    "fusion_modal_weights"
                ],
                return_counterfactual_cache=(
                    self.counterfactual_diagnostics
                ),
            )
            score = torch.sigmoid(final_logit).unsqueeze(1)
        info = {"action": [action1, action2, action3]}
        if self.cmsr_diagnostics:
            info["cmsr_mixed_temporal"] = temporal_stage2.permute(
                0, 2, 1
            ).contiguous()
        if self.reference_delta_diagnostics:
            streams = {
                "rgb": tuple(feats[0][1:4]),
                "flow": tuple(feats[1][1:4]),
                "audio": tuple(feats[2][1:4]),
                "mixed": (
                    reference_stage1,
                    reference_stage2,
                    reference_stage3,
                ),
            }
            expected_steps = tuple(
                value.shape[2] for value in streams["mixed"]
            )
            for name, values in streams.items():
                steps = tuple(value.shape[2] for value in values)
                if steps != expected_steps:
                    raise ValueError(
                        "MULTIMODAL_STAGE_ALIGNMENT_FAIL: {} {} != {}"
                        .format(name, steps, expected_steps)
                    )
            info["reference_delta_features"] = {
                "streams": streams,
                "valid_masks": self._reference_stage_masks(
                    input_feats.get("valid_mask"), expected_steps
                ),
            }
        if scorer_diagnostics is not None:
            info["scorer_diagnostics"] = scorer_diagnostics
        if (
                self.rubric_mode != "none"
                and (self.training or self.rubric_diagnostics)):
            info["rubric_predictions"] = self.rubric_auxiliary(
                stage3.squeeze(dim=2)
            )
        if (
                self.ordinal_grade_weight > 0
                or (
                    self.ordinal_coral_weight > 0
                    and (self.training or self.coral_diagnostics)
                )
                or self.ordinal_prototype_weight > 0
                or self.quality_embedding_only):
            quality_embedding = F.normalize(
                self.quality_projector(stage3.squeeze(dim=2)),
                dim=1,
            )
            info["quality_embedding"] = quality_embedding
            if self.ordinal_grade_weight > 0:
                info["quality_logits"] = self.quality_classifier(
                    quality_embedding
                )
            if (
                    self.ordinal_coral_weight > 0
                    and (self.training or self.coral_diagnostics)):
                info["coral_logits"] = self._coral_logits(
                    quality_embedding
                )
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
            quality_logits=None, coral_logits=None,
            rubric_predictions=None, rubric_labels=None,
            scorer_diagnostics=None, **kwargs):
        del kwargs
        prediction = prediction.reshape(-1)
        label = label.reshape(-1)
        score_loss = self.mse(prediction, label)
        components = {
            "score_mse": score_loss,
            "objective": score_loss,
        }
        if scorer_diagnostics is not None:
            temporal = scorer_diagnostics["temporal_residual"]
            global_logit = scorer_diagnostics["global_logit"]
            beta = scorer_diagnostics["beta"]
            components.update({
                "scorer_beta": beta.mean(),
                "scorer_temporal_residual_mean": temporal.mean(),
                "scorer_temporal_residual_std": temporal.std(
                    unbiased=False
                ),
                "scorer_global_logit_mean": global_logit.mean(),
                "scorer_global_logit_std": global_logit.std(
                    unbiased=False
                ),
                "scorer_residual_to_global_ratio": (
                    (beta * temporal).abs()
                    / global_logit.abs().clamp_min(1e-8)
                ).mean(),
            })
        if self.rubric_mode != "none":
            if rubric_predictions is None or rubric_labels is None:
                raise ValueError(
                    "rubric predictions and labels are required"
                )
            factor_loss, per_factor = self.rubric_auxiliary.factor_loss(
                rubric_predictions, rubric_labels
            )
            weighted_factor = self.rubric_factor_weight * factor_loss
            objective = score_loss + weighted_factor
            components.update({
                "rubric_factor_loss": factor_loss,
                "weighted_rubric_factor": weighted_factor,
            })
            for name, value in per_factor.items():
                components["rubric_{}_mse".format(name)] = value
            if self.rubric_mode == "factor_rule":
                reconstructed = self.rubric_auxiliary.rule_total_normalized(
                    rubric_predictions, self.rubric_total_scale
                )
                target_total = rubric_labels["total"].reshape(-1).to(
                    device=reconstructed.device,
                    dtype=reconstructed.dtype,
                )
                mask = rubric_labels["factor_mask"].to(
                    device=reconstructed.device
                )
                valid = torch.all(mask > 0, dim=1)
                if valid.any():
                    rule_loss = self.mse(
                        reconstructed[valid], target_total[valid]
                    )
                else:
                    rule_loss = reconstructed.sum() * 0.0
                weighted_rule = self.rubric_rule_weight * rule_loss
                objective = objective + weighted_rule
                components.update({
                    "rubric_rule_loss": rule_loss,
                    "weighted_rubric_rule": weighted_rule,
                })
            components["weighted_auxiliary"] = objective - score_loss
            components["rubric_loss_scale_ratio"] = (
                (objective - score_loss).detach()
                / score_loss.detach().clamp_min(1e-12)
            )
            components["objective"] = objective
            return components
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
        if self.ordinal_coral_weight > 0:
            if coral_logits is None:
                raise ValueError(
                    "coral_logits is required for CORAL loss"
                )
            grades = torch.bucketize(
                label.detach(), self.ordinal_thresholds
            )
            levels = torch.arange(
                1, self.ordinal_num_grades,
                device=label.device,
            ).unsqueeze(0)
            target = (grades.unsqueeze(1) >= levels).to(
                coral_logits.dtype
            )
            coral_loss = F.binary_cross_entropy_with_logits(
                coral_logits, target
            )
            accuracy = (
                (coral_logits >= 0) == (target >= 0.5)
            ).to(coral_logits.dtype).mean()
            binary_accuracy = (
                (coral_logits >= 0) == (target >= 0.5)
            ).to(coral_logits.dtype).mean(dim=0)
            predicted_grade = (coral_logits >= 0).sum(dim=1)
            thresholds = self.coral_thresholds()
            gaps = thresholds[1:] - thresholds[:-1]
            weighted = self.ordinal_coral_weight * coral_loss
            components.update({
                "coral_loss": coral_loss,
                "coral_binary_accuracy": accuracy,
                "coral_rank_violation": (gaps <= 0).to(
                    coral_logits.dtype
                ).sum(),
                "weighted_auxiliary": weighted,
                "objective": score_loss + weighted,
            })
            for index, value in enumerate(binary_accuracy):
                components[f"coral_binary_accuracy_{index + 1}"] = value
            for index, value in enumerate(thresholds):
                components[f"coral_threshold_{index + 1}"] = value
            for index, value in enumerate(gaps):
                components[f"coral_gap_{index + 1}"] = value
            for grade in range(self.ordinal_num_grades):
                components[f"coral_grade_{grade + 1}_fraction"] = (
                    (predicted_grade == grade).to(
                        coral_logits.dtype
                    ).mean()
                )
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

    def coral_thresholds(self):
        """Return strictly ordered CORAL thresholds."""
        if self.ordinal_coral_weight <= 0:
            raise RuntimeError("CORAL is not enabled")
        if self.coral_threshold_deltas.numel() == 0:
            return self.coral_threshold_base
        gaps = F.softplus(self.coral_threshold_deltas)
        return torch.cat([
            self.coral_threshold_base,
            self.coral_threshold_base + torch.cumsum(gaps, dim=0),
        ])

    def _coral_logits(self, quality_embedding):
        score = self.coral_score(quality_embedding)
        return score - self.coral_thresholds().unsqueeze(0)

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
        if self.ordinal_prototype_target_mode == "continuous":
            soft_target = self._continuous_prototype_targets(
                target, embedding.dtype
            )
        else:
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

    def _continuous_prototype_targets(self, target, dtype):
        """Interpolate only between adjacent train-score grade centers."""
        if not hasattr(self, "ordinal_grade_centers"):
            raise RuntimeError("continuous grade centers are unavailable")
        target = target.detach().reshape(-1)
        centers = self.ordinal_grade_centers.to(
            device=target.device, dtype=target.dtype
        )
        right = torch.bucketize(target, centers)
        right = right.clamp(1, self.ordinal_num_grades - 1)
        left = right - 1
        lower = centers[left]
        upper = centers[right]
        fraction = ((target - lower) / (upper - lower)).clamp(0, 1)
        left_target = F.one_hot(
            left, num_classes=self.ordinal_num_grades
        ).to(dtype)
        right_target = F.one_hot(
            right, num_classes=self.ordinal_num_grades
        ).to(dtype)
        return (
            left_target * (1 - fraction).to(dtype).unsqueeze(1)
            + right_target * fraction.to(dtype).unsqueeze(1)
        )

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
