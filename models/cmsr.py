import copy
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITIES = ("V", "F", "A")
MODE_NAMES = ("temporal_masked_recovery", "cmsr")


def _seeded_permutation(size, *parts):
    payload = "\x1f".join(str(value) for value in parts).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randperm(size, generator=generator)


def shuffle_other_modalities(
        input_feats, valid_mask, target_modality, kind, seed_parts=()):
    if kind not in ("temporal", "cross_video"):
        raise ValueError("unknown CMSR shuffle kind")
    result = {name: value.clone() for name, value in input_feats.items()}
    lengths = valid_mask.to(dtype=torch.int64).sum(dim=1).cpu()
    for modality in MODALITIES:
        if modality == target_modality:
            continue
        value = result[modality]
        if kind == "temporal":
            for row, length_value in enumerate(lengths.tolist()):
                order = _seeded_permutation(
                    length_value, *seed_parts, modality, row
                ).to(value.device)
                value[row, :length_value] = value[
                    row, :length_value
                ].index_select(0, order)
        else:
            for length_value in sorted(set(lengths.tolist())):
                rows = torch.nonzero(
                    lengths == length_value, as_tuple=False
                ).reshape(-1)
                if rows.numel() < 2:
                    continue
                order = _seeded_permutation(
                    rows.numel(), *seed_parts, modality, length_value
                )
                # A cyclic shift guarantees no sample keeps its own source.
                sources = rows[order.roll(1)].to(value.device)
                targets = rows[order].to(value.device)
                value[targets] = value.index_select(0, sources)
    return result


def final_valid_mask(valid_mask):
    value = valid_mask.to(dtype=torch.float32).unsqueeze(1)
    value = F.max_pool1d(value, 2, 2)
    value = F.max_pool1d(value, 2, 2)
    return value.squeeze(1) > 0


def final_mask_to_input(final_mask, input_steps):
    value = final_mask.repeat_interleave(4, dim=1)
    if value.shape[1] < input_steps:
        value = F.pad(value, (0, input_steps - value.shape[1]))
    return value[:, :input_steps]


def deterministic_segment_mask(
        valid_mask, sample_ids, task, seed, epoch, batch_index,
        mask_ratio=0.25):
    if mask_ratio != 0.25:
        raise ValueError("CMSR mask_ratio is frozen at 0.25")
    pooled_valid = final_valid_mask(valid_mask)
    result = torch.zeros_like(pooled_valid)
    trace = []
    for row, sample_id in enumerate(sample_ids):
        count = int(pooled_valid[row].sum().item())
        if count < 1:
            raise ValueError("INVALID_VALID_LENGTH")
        length = max(1, int(math.ceil(mask_ratio * count)))
        payload = "\x1f".join((
            str(task), str(seed), str(epoch), str(batch_index),
            str(sample_id),
        )).encode("utf-8")
        number = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        start = number % (count - length + 1)
        result[row, start:start + length] = True
        trace.append((str(sample_id), int(start), int(length), int(count)))
    if torch.any(result & ~pooled_valid):
        raise RuntimeError("CMSR_MASKED_PADDING")
    return result, trace


def masked_average_pool(value, valid_mask):
    """Apply the two real PAMFN 2/2 pools without averaging padding."""
    mask = valid_mask.to(dtype=value.dtype).unsqueeze(2)
    result = value
    for _ in range(2):
        numerator = F.avg_pool1d(
            (result * mask).transpose(1, 2), 2, 2
        ).transpose(1, 2) * 2.0
        denominator = F.avg_pool1d(
            mask.transpose(1, 2), 2, 2
        ).transpose(1, 2) * 2.0
        result = numerator / denominator.clamp_min(1.0)
        mask = denominator.gt(0).to(dtype=value.dtype)
    return result, mask.squeeze(2) > 0


def cosine_recovery_loss(prediction, target, mask):
    prediction = F.normalize(prediction, dim=-1)
    target = F.normalize(target.detach(), dim=-1)
    selected = mask.to(dtype=torch.bool)
    if not torch.any(selected):
        raise ValueError("INVALID_VALID_LENGTH")
    per_position = 1.0 - (prediction * target).sum(dim=-1)
    return per_position[selected].mean()


class RecoveryHead(nn.Module):
    def __init__(self, input_dim, target_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, target_dim),
        )

    def forward(self, value):
        return self.layers(value)


class CMSRPretrainer(nn.Module):
    def __init__(self, pamfn, mode):
        super().__init__()
        if mode not in MODE_NAMES:
            raise ValueError("unknown CMSR mode: {}".format(mode))
        self.pamfn = pamfn
        self.mode = mode
        self.pamfn.cmsr_diagnostics = True

        branches = {
            "V": self.pamfn.model_r,
            "F": self.pamfn.model_f,
            "A": self.pamfn.model_a,
        }
        target_embeddings = {}
        dimensions = {}
        for name, branch in branches.items():
            target = copy.deepcopy(branch.embedding)
            target.requires_grad_(False)
            target.eval()
            target_embeddings[name] = target
            dimensions[name] = int(branch.embedding[-3].num_features)
        self.target_embeddings = nn.ModuleDict(target_embeddings)
        if len(set(dimensions.values())) != 1:
            raise ValueError("CMSR_MODALITY_EMBEDDING_DIMENSION_MISMATCH")
        target_dim = next(iter(dimensions.values()))
        mixed_dim = int(self.pamfn.fc[1].in_channels)
        self.mask_tokens = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(1, target_dim, 1))
            for name in MODALITIES
        })
        self.recovery_heads = nn.ModuleDict({
            name: RecoveryHead(mixed_dim, dimensions[name])
            for name in MODALITIES
        })

        # RGB and Flow are detached by the original phase-2 path. Freeze their
        # branch weights explicitly while allowing gradients to reach the new
        # mask tokens through those fixed computations.
        self.pamfn.model_r.requires_grad_(False)
        self.pamfn.model_f.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.target_embeddings.eval()
        return self

    @staticmethod
    def _branch_map(pamfn):
        return {
            "V": pamfn.model_r,
            "F": pamfn.model_f,
            "A": pamfn.model_a,
        }

    def _target_latent(self, input_feats, modality):
        branch = self._branch_map(self.pamfn)[modality]
        value = input_feats[modality]
        if value.ndim == 4:
            value = value.mean(dim=2)
        value = value.permute(0, 2, 1).contiguous()
        with torch.no_grad():
            target = self.target_embeddings[modality](value)
        return target.permute(0, 2, 1).contiguous()

    def forward(
            self, input_feats, valid_mask, sample_ids, task, seed,
            epoch, batch_index, target_modality=None):
        modality = target_modality or MODALITIES[batch_index % 3]
        if modality not in MODALITIES:
            raise ValueError("unknown target modality")
        final_mask, trace = deterministic_segment_mask(
            valid_mask, sample_ids, task, seed, epoch, batch_index
        )
        input_mask = final_mask_to_input(final_mask, valid_mask.shape[1])
        input_mask = input_mask & valid_mask.to(dtype=torch.bool)

        overrides = {}
        for name, branch in self._branch_map(self.pamfn).items():
            embedded = branch.embed_input(input_feats)
            if name == modality:
                token = self.mask_tokens[name].expand(
                    embedded.shape[0], -1, embedded.shape[2]
                )
                embedded = torch.where(
                    input_mask.unsqueeze(1), token, embedded
                )
            elif self.mode == "temporal_masked_recovery":
                embedded = torch.zeros_like(embedded)
            overrides[name] = embedded

        model_input = dict(input_feats)
        model_input["_embedding_overrides"] = overrides
        _, information = self.pamfn(model_input)
        mixed = information["cmsr_mixed_temporal"]
        if mixed.shape[1] != final_mask.shape[1]:
            raise ValueError(
                "CMSR_POOL_ALIGNMENT_FAIL: {} != {}".format(
                    mixed.shape[1], final_mask.shape[1]
                )
            )
        target = self._target_latent(input_feats, modality)
        target, target_valid = masked_average_pool(target, valid_mask)
        loss_mask = final_mask & target_valid
        prediction = self.recovery_heads[modality](mixed)
        loss = cosine_recovery_loss(prediction, target, loss_mask)

        selected_prediction = F.normalize(
            prediction[loss_mask], dim=-1
        )
        selected_target = F.normalize(target[loss_mask], dim=-1)
        return {
            "loss": loss,
            "target_modality": modality,
            "prediction": prediction,
            "target": target,
            "loss_mask": loss_mask,
            "final_valid_mask": target_valid,
            "input_mask": input_mask,
            "mask_trace": trace,
            "prediction_variance": selected_prediction.var(
                dim=0, unbiased=False
            ).mean(),
            "target_variance": selected_target.var(
                dim=0, unbiased=False
            ).mean(),
        }

    def pamfn_state_for_supervised(self, initial_score_head):
        self.pamfn.fc.load_state_dict(initial_score_head)
        self.pamfn.cmsr_diagnostics = False
        return copy.deepcopy(self.pamfn.state_dict())
