import torch
import torch.nn as nn


class RubricAuxiliary(nn.Module):
    """Minimal linear heads for verified RG rubric factors."""

    def __init__(self, input_dim, factor_names, normalization_stats):
        super().__init__()
        self.factor_names = tuple(factor_names)
        if not self.factor_names:
            raise ValueError("rubric auxiliary requires factor names")
        self.heads = nn.ModuleDict({
            name: nn.Linear(input_dim, 1)
            for name in self.factor_names
        })
        minimums = []
        ranges = []
        for name in self.factor_names:
            stats = normalization_stats.get(name, {})
            minimum = float(stats.get("min", 0.0))
            maximum = float(stats.get("max", 0.0))
            if maximum <= minimum:
                raise ValueError("INVALID_FACTOR_RANGE: {}".format(name))
            minimums.append(minimum)
            ranges.append(maximum - minimum)
        self.register_buffer(
            "factor_minimums", torch.tensor(minimums, dtype=torch.float32)
        )
        self.register_buffer(
            "factor_ranges", torch.tensor(ranges, dtype=torch.float32)
        )

    def forward(self, feature):
        return torch.cat([
            self.heads[name](feature) for name in self.factor_names
        ], dim=1)

    def normalize_targets(self, rubric_labels, dtype, device):
        raw = torch.stack([
            rubric_labels[name].reshape(-1).to(device=device, dtype=dtype)
            for name in self.factor_names
        ], dim=1)
        return (
            (raw - self.factor_minimums.to(dtype=dtype))
            / self.factor_ranges.to(dtype=dtype)
        )

    def raw_predictions(self, normalized_prediction):
        return (
            normalized_prediction * self.factor_ranges.to(
                dtype=normalized_prediction.dtype
            )
            + self.factor_minimums.to(dtype=normalized_prediction.dtype)
        )

    def factor_loss(self, prediction, rubric_labels):
        target = self.normalize_targets(
            rubric_labels, prediction.dtype, prediction.device
        )
        mask = rubric_labels["factor_mask"].to(
            device=prediction.device, dtype=prediction.dtype
        )
        if tuple(mask.shape) != tuple(prediction.shape):
            raise ValueError("rubric factor mask shape mismatch")
        squared = (prediction - target) ** 2
        losses = []
        for index, name in enumerate(self.factor_names):
            denominator = mask[:, index].sum()
            if denominator.item() <= 0:
                losses.append(prediction[:, index].sum() * 0.0)
            else:
                losses.append(
                    (squared[:, index] * mask[:, index]).sum()
                    / denominator
                )
        return torch.stack(losses).mean(), dict(zip(self.factor_names, losses))

    def rule_total_normalized(self, prediction, total_scale):
        required = ("difficulty", "execution", "penalty")
        if not all(name in self.factor_names for name in required):
            raise RuntimeError("verified RG rule requires D/E/P factors")
        raw = self.raw_predictions(prediction)
        by_name = {
            name: raw[:, index]
            for index, name in enumerate(self.factor_names)
        }
        return (
            by_name["difficulty"]
            + by_name["execution"]
            - by_name["penalty"]
        ) / float(total_scale)

    def normalization_stats(self):
        return {
            name: {
                "min": float(self.factor_minimums[index].item()),
                "max": float(
                    self.factor_minimums[index].item()
                    + self.factor_ranges[index].item()
                ),
            }
            for index, name in enumerate(self.factor_names)
        }
