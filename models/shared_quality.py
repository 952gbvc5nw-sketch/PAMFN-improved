import math

import torch
import torch.nn as nn
import torch.nn.functional as F


QUALITY_MODES = (
    "joint_independent",
    "hard_shared",
    "shared_residual",
)


class SharedQualityObjective(nn.Module):
    """Ordered-prototype objective used only by joint action training."""

    def __init__(
            self, actions, thresholds, quality_mode,
            num_grades=4, prototype_dim=128, temperature=0.1,
            order_margin=0.1, residual_rho=0.1, eps=1e-8):
        super().__init__()
        if quality_mode not in QUALITY_MODES:
            raise ValueError(
                f"quality_mode must be one of {QUALITY_MODES}"
            )
        if len(actions) < 2 or len(set(actions)) != len(actions):
            raise ValueError("actions must contain unique action names")
        if num_grades < 2 or prototype_dim < 1:
            raise ValueError("invalid prototype shape")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(order_margin) or order_margin < 0:
            raise ValueError("order_margin must be finite and non-negative")
        if not math.isfinite(residual_rho) or residual_rho <= 0:
            raise ValueError("residual_rho must be finite and positive")

        self.actions = tuple(actions)
        self.action_to_id = {
            action: index for index, action in enumerate(self.actions)
        }
        self.quality_mode = quality_mode
        self.num_grades = int(num_grades)
        self.prototype_dim = int(prototype_dim)
        self.temperature = float(temperature)
        self.order_margin = float(order_margin)
        self.residual_rho = float(residual_rho)
        self.eps = float(eps)

        for action in self.actions:
            values = torch.as_tensor(
                thresholds[action], dtype=torch.float32
            )
            if (
                    values.shape != (self.num_grades - 1,)
                    or not torch.isfinite(values).all()
                    or not torch.all(values[:-1] < values[1:])):
                raise ValueError(
                    f"invalid train-only thresholds for {action}"
                )
            self.register_buffer(f"thresholds_{action}", values)

        if self.quality_mode == "joint_independent":
            self.private_prototypes = nn.ParameterDict()
            self.private_axes = nn.ParameterDict()
            for action in self.actions:
                prototypes = nn.Parameter(torch.empty(
                    self.num_grades, self.prototype_dim
                ))
                axis = nn.Parameter(torch.empty(self.prototype_dim))
                nn.init.normal_(prototypes, std=0.02)
                nn.init.normal_(axis, std=0.02)
                self.private_prototypes[action] = prototypes
                self.private_axes[action] = axis
        else:
            self.global_prototypes = nn.Parameter(torch.empty(
                self.num_grades, self.prototype_dim
            ))
            self.global_axis = nn.Parameter(
                torch.empty(self.prototype_dim)
            )
            nn.init.normal_(self.global_prototypes, std=0.02)
            nn.init.normal_(self.global_axis, std=0.02)
            if self.quality_mode == "shared_residual":
                self.residual_raw = nn.Parameter(torch.zeros(
                    len(self.actions), self.num_grades,
                    self.prototype_dim,
                ))

    def thresholds_for(self, action):
        self._action_id(action)
        return getattr(self, f"thresholds_{action}")

    def prototype_parameter(self, action):
        self._action_id(action)
        if self.quality_mode == "joint_independent":
            return self.private_prototypes[action]
        return self.global_prototypes

    def axis_parameter(self, action):
        self._action_id(action)
        if self.quality_mode == "joint_independent":
            return self.private_axes[action]
        return self.global_axis

    def prototypes_for(self, action):
        action_id = self._action_id(action)
        if self.quality_mode == "joint_independent":
            return F.normalize(
                self.private_prototypes[action], dim=1
            )
        if self.quality_mode == "hard_shared":
            return F.normalize(self.global_prototypes, dim=1)
        return self.all_effective_prototypes()[action_id]

    def axis_for(self, action):
        return F.normalize(self.axis_parameter(action), dim=0)

    def bounded_residuals(self):
        if self.quality_mode != "shared_residual":
            raise RuntimeError(
                "bounded_residuals is only valid for shared_residual"
            )
        centered = self.residual_raw - self.residual_raw.mean(
            dim=0, keepdim=True
        )
        norm = torch.norm(
            centered, p=2, dim=-1, keepdim=True
        )
        safe_norm = norm.clamp_min(self.eps)
        scale = torch.tanh(norm) / safe_norm
        # Use the continuous limit tanh(x) / x -> 1 at zero. This keeps
        # zero initialization learnable while preserving the L2 bound.
        scale = torch.where(
            norm > self.eps, scale, torch.ones_like(scale)
        )
        return self.residual_rho * scale * centered

    def all_effective_prototypes(self):
        if self.quality_mode == "joint_independent":
            return torch.stack([
                F.normalize(self.private_prototypes[action], dim=1)
                for action in self.actions
            ])
        global_prototypes = F.normalize(
            self.global_prototypes, dim=1
        )
        if self.quality_mode == "hard_shared":
            return global_prototypes.unsqueeze(0).expand(
                len(self.actions), -1, -1
            )
        return F.normalize(
            global_prototypes.unsqueeze(0) + self.bounded_residuals(),
            dim=-1,
        )

    def loss_components(self, action, embedding, target):
        prototypes = self.prototypes_for(action)
        logits = (
            embedding @ prototypes.transpose(0, 1)
            / self.temperature
        )
        soft_target = self._soft_targets(
            action, target, embedding.dtype
        )
        prototype_loss = -(
            soft_target * F.log_softmax(logits, dim=1)
        ).sum(dim=1).mean()
        order_loss = self.order_loss(action)
        return {
            "prototype_classification": prototype_loss,
            "prototype_order": order_loss,
        }

    def adjacent_distances(self):
        """Return within-action adjacent-grade distances [A, K - 1]."""
        prototypes = self.all_effective_prototypes()
        return torch.norm(
            prototypes[:, 1:] - prototypes[:, :-1], p=2, dim=-1
        )

    def cross_action_relation_loss(self):
        """Match private adjacent-distance profiles without aligning spaces."""
        if self.quality_mode != "joint_independent":
            raise RuntimeError(
                "cross-action relation loss requires joint_independent"
            )
        distances = self.adjacent_distances()
        pairwise = (
            distances.unsqueeze(1) - distances.unsqueeze(0)
        ).pow(2)
        pair_mask = torch.triu(
            torch.ones(
                len(self.actions), len(self.actions),
                dtype=torch.bool, device=distances.device,
            ),
            diagonal=1,
        )
        return pairwise[pair_mask].mean()

    def order_loss(self, action):
        if self.quality_mode == "joint_independent":
            return self._prototype_order_loss(
                self.prototypes_for(action), self.axis_for(action)
            )

        axis = F.normalize(self.global_axis, dim=0)
        global_prototypes = F.normalize(
            self.global_prototypes, dim=1
        )
        global_order = self._prototype_order_loss(
            global_prototypes, axis
        )
        if self.quality_mode == "hard_shared":
            return global_order

        effective_order = torch.stack([
            self._prototype_order_loss(prototypes, axis)
            for prototypes in self.all_effective_prototypes()
        ]).mean()
        # Averaging the global and action-effective constraints makes the
        # zero-residual objective exactly match hard_shared.
        return 0.5 * (global_order + effective_order)

    def diagnostics(self):
        effective = self.all_effective_prototypes().detach()
        if self.quality_mode == "joint_independent":
            axes = torch.stack([
                F.normalize(self.private_axes[action], dim=0)
                for action in self.actions
            ]).detach()
            positions = torch.einsum("akd,ad->ak", effective, axes)
            global_positions = None
            global_gaps = None
        else:
            axis = F.normalize(self.global_axis, dim=0).detach()
            positions = torch.einsum("akd,d->ak", effective, axis)
            global_proto = F.normalize(
                self.global_prototypes, dim=1
            ).detach()
            global_positions = global_proto @ axis
            global_gaps = global_positions[1:] - global_positions[:-1]
        effective_gaps = positions[:, 1:] - positions[:, :-1]
        effective_ordinal = (effective_gaps <= 0).sum(dim=1)
        effective_margin = (
            effective_gaps < self.order_margin
        ).sum(dim=1)

        result = {
            "effective_prototypes": effective.cpu(),
            "effective_positions": positions.cpu(),
            "effective_gaps": effective_gaps.cpu(),
            "effective_ordinal_violations":
                effective_ordinal.cpu(),
            "effective_margin_violations": effective_margin.cpu(),
            "ordinal_violations": int(effective_ordinal.sum().item()),
            "margin_violations": int(effective_margin.sum().item()),
        }
        if self.quality_mode == "joint_independent":
            adjacent_distances = torch.norm(
                effective[:, 1:] - effective[:, :-1],
                p=2, dim=-1,
            )
            distance_variance = adjacent_distances.var(
                dim=0, unbiased=False
            )
            within_action_cosine = torch.matmul(
                effective, effective.transpose(1, 2)
            )
            off_diagonal_mask = ~torch.eye(
                self.num_grades, dtype=torch.bool,
                device=effective.device,
            )
            max_off_diagonal_cosine = within_action_cosine[
                :, off_diagonal_mask
            ].max(dim=1)[0]
            min_pair_distance = torch.cdist(
                effective, effective, p=2
            ).masked_fill(
                ~off_diagonal_mask.unsqueeze(0), float("inf")
            ).flatten(1).min(dim=1)[0]
            collapse_flags = (
                (max_off_diagonal_cosine >= 0.98)
                | (effective_ordinal > 0)
            )
            result.update({
                "private_prototypes_raw": torch.stack([
                    self.private_prototypes[action].detach()
                    for action in self.actions
                ]).cpu(),
                "private_axes_raw": torch.stack([
                    self.private_axes[action].detach()
                    for action in self.actions
                ]).cpu(),
                "adjacent_distances": adjacent_distances.cpu(),
                "adjacent_distances_by_action": {
                    action: adjacent_distances[index].cpu()
                    for index, action in enumerate(self.actions)
                },
                "adjacent_distance_variance":
                    distance_variance.cpu(),
                "adjacent_distance_variance_mean": float(
                    distance_variance.mean().item()
                ),
                "within_action_max_prototype_cosine":
                    max_off_diagonal_cosine.cpu(),
                "within_action_min_prototype_distance":
                    min_pair_distance.cpu(),
                "prototype_collapse_flags": collapse_flags.cpu(),
                "prototype_collapse_by_action": {
                    action: bool(collapse_flags[index].item())
                    for index, action in enumerate(self.actions)
                },
                "prototype_collapse_count": int(
                    collapse_flags.sum().item()
                ),
            })
        else:
            same_grade_cosine = torch.einsum(
                "akd,bkd->kab", effective, effective
            )
            result["same_grade_action_cosine"] = (
                same_grade_cosine.cpu()
            )
        if global_positions is not None:
            result.update({
                "global_prototypes_raw":
                    self.global_prototypes.detach().cpu(),
                "global_prototypes": F.normalize(
                    self.global_prototypes, dim=1
                ).detach().cpu(),
                "global_axis_raw": self.global_axis.detach().cpu(),
                "global_axis": F.normalize(
                    self.global_axis, dim=0
                ).detach().cpu(),
                "global_positions": global_positions.cpu(),
                "global_gaps": global_gaps.cpu(),
                "global_ordinal_violations": int(
                    (global_gaps <= 0).sum().item()
                ),
                "global_margin_violations": int(
                    (global_gaps < self.order_margin).sum().item()
                ),
            })
        if self.quality_mode == "shared_residual":
            residuals = self.bounded_residuals().detach()
            magnitudes = torch.norm(
                residuals, p=2, dim=-1
            )
            result.update({
                "residual_raw": self.residual_raw.detach().cpu(),
                "residuals": residuals.cpu(),
                "residual_magnitudes": magnitudes.cpu(),
                "residual_action_magnitudes":
                    torch.norm(
                        residuals.flatten(1), p=2, dim=1
                    ).cpu(),
                "residual_saturation_ratio": float(
                    (magnitudes >= 0.95 * self.residual_rho)
                    .float().mean().item()
                ),
            })
        return result

    def quality_parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def _action_id(self, action):
        try:
            return self.action_to_id[action]
        except KeyError as error:
            raise ValueError(f"unknown action: {action}") from error

    def _soft_targets(self, action, target, dtype):
        bins = torch.bucketize(
            target.detach(), self.thresholds_for(action)
        )
        class_ids = torch.arange(
            self.num_grades, device=target.device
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
        return soft_target / soft_target.sum(dim=1, keepdim=True)

    def _prototype_order_loss(self, prototypes, axis):
        positions = prototypes @ axis
        gaps = positions[1:] - positions[:-1]
        return F.relu(self.order_margin - gaps).mean()
