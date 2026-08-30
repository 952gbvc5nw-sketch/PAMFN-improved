"""Parameter-free ordinal contrastive objectives for Ordered Prototype.

The functions in this module are intentionally independent from PAMFN.  They
add no trainable parameters and support PyTorch 1.8 used by the project.
"""

import math

import torch
import torch.nn.functional as F


ORDINAL_CONTRASTIVE_MODES = (
    "none",
    "npair",
    "fixed_ordinal_margin",
    "prototype_calibrated",
)


def fixed_ordinal_margin_matrix(
        num_grades, device=None, dtype=torch.float32,
        margin_per_grade=0.1):
    grades = torch.arange(num_grades, device=device, dtype=dtype)
    return (
        grades[:, None] - grades[None, :]
    ).abs() * float(margin_per_grade)


def prototype_calibrated_margin_matrix(
        prototypes, quality_axis, max_margin=0.3,
        fallback_margin_per_grade=0.1, eps=1e-6):
    """Return detached KxK margins and diagnostics.

    A non-positive adjacent gap or degenerate end-to-end span makes the
    prototype geometry unsuitable for calibration.  In that case the fixed
    ordinal margin is used for the complete epoch.
    """
    with torch.no_grad():
        normalized_prototypes = F.normalize(prototypes.detach(), dim=1)
        normalized_axis = F.normalize(quality_axis.detach(), dim=0)
        positions = normalized_prototypes @ normalized_axis
        gaps = positions[1:] - positions[:-1]
        span = positions[-1] - positions[0]
        finite = bool(torch.isfinite(positions).all().item())
        valid = (
            finite
            and float(span.item()) > eps
            and bool((gaps > 0).all().item())
        )
        if valid:
            distance = (
                positions[:, None] - positions[None, :]
            ).abs()
            margins = float(max_margin) * distance / span
            margins = margins.clamp(min=0.0, max=float(max_margin))
            fallback = False
        else:
            margins = fixed_ordinal_margin_matrix(
                prototypes.shape[0],
                device=prototypes.device,
                dtype=prototypes.dtype,
                margin_per_grade=fallback_margin_per_grade,
            )
            fallback = True
    return margins.detach(), {
        "positions": positions.detach(),
        "gaps": gaps.detach(),
        "span": span.detach(),
        "fallback": fallback,
    }


def contrastive_warmup_scale(current_epoch, total_epochs):
    if total_epochs < 1:
        raise ValueError("total_epochs must be positive")
    warmup_epochs = max(1, int(math.ceil(total_epochs * 0.1)))
    return min(1.0, float(current_epoch + 1) / warmup_epochs)


def ordinal_contrastive_loss(
        embedding, grades, margin_matrix):
    """Compute anchor-balanced positive-negative hinge loss.

    Each valid anchor contributes equally.  Within an anchor, every available
    same-grade positive and different-grade negative combination contributes
    equally.  Invalid anchors are omitted; an all-invalid batch returns a
    differentiable zero.
    """
    if embedding.ndim != 2:
        raise ValueError("embedding must have shape [B, D]")
    grades = grades.reshape(-1).long()
    if embedding.shape[0] != grades.numel():
        raise ValueError("embedding and grades batch sizes differ")
    if margin_matrix.ndim != 2 or (
            margin_matrix.shape[0] != margin_matrix.shape[1]):
        raise ValueError("margin_matrix must be square")
    if grades.numel() and (
            int(grades.min().item()) < 0
            or int(grades.max().item()) >= margin_matrix.shape[0]):
        raise ValueError("grade index is outside margin_matrix")

    normalized = F.normalize(embedding, dim=1)
    similarity = normalized @ normalized.transpose(0, 1)
    anchor_losses = []
    active = []
    positive_values = []
    negative_values = []
    used_margins = []
    gap_triplets = [0] * (margin_matrix.shape[0] - 1)
    triplet_count = 0

    for anchor in range(grades.numel()):
        same = grades == grades[anchor]
        same[anchor] = False
        different = grades != grades[anchor]
        positive_ids = torch.nonzero(same, as_tuple=False).reshape(-1)
        negative_ids = torch.nonzero(
            different, as_tuple=False
        ).reshape(-1)
        if positive_ids.numel() == 0 or negative_ids.numel() == 0:
            continue

        positive_similarity = similarity[anchor, positive_ids]
        negative_similarity = similarity[anchor, negative_ids]
        negative_grades = grades[negative_ids]
        margins = margin_matrix[grades[anchor], negative_grades].detach()
        hinge = F.relu(
            negative_similarity[:, None]
            - positive_similarity[None, :]
            + margins[:, None]
        )
        anchor_losses.append(hinge.mean())
        active.append((hinge > 0).float().reshape(-1))
        positive_values.append(positive_similarity.detach())
        negative_values.append(negative_similarity.detach())
        used_margins.append(
            margins[:, None].expand_as(hinge).detach().reshape(-1)
        )
        triplet_count += int(hinge.numel())
        gaps = (negative_grades - grades[anchor]).abs()
        for gap in range(1, margin_matrix.shape[0]):
            gap_triplets[gap - 1] += int(
                (gaps == gap).sum().item() * positive_ids.numel()
            )

    zero = embedding.sum() * 0.0
    if anchor_losses:
        loss = torch.stack(anchor_losses).mean()
        active_ratio = torch.cat(active).mean()
        positive_mean = torch.cat(positive_values).mean()
        negative_mean = torch.cat(negative_values).mean()
        all_margins = torch.cat(used_margins)
        margin_min = all_margins.min()
        margin_mean = all_margins.mean()
        margin_max = all_margins.max()
    else:
        loss = zero
        active_ratio = zero.detach()
        positive_mean = zero.detach()
        negative_mean = zero.detach()
        margin_min = zero.detach()
        margin_mean = zero.detach()
        margin_max = zero.detach()

    device = embedding.device
    dtype = embedding.dtype
    diagnostics = {
        "valid_anchor_count": torch.tensor(
            float(len(anchor_losses)), device=device, dtype=dtype
        ),
        "valid_anchor_ratio": torch.tensor(
            float(len(anchor_losses)) / max(1, grades.numel()),
            device=device,
            dtype=dtype,
        ),
        "triplet_count": torch.tensor(
            float(triplet_count), device=device, dtype=dtype
        ),
        "empty_contrastive_batch": torch.tensor(
            float(not anchor_losses), device=device, dtype=dtype
        ),
        "active_hinge_ratio": active_ratio.detach(),
        "positive_similarity": positive_mean.detach(),
        "negative_similarity": negative_mean.detach(),
        "margin_min": margin_min.detach(),
        "margin_mean": margin_mean.detach(),
        "margin_max": margin_max.detach(),
    }
    for gap, count in enumerate(gap_triplets, start=1):
        diagnostics[f"gap{gap}_triplet_count"] = torch.tensor(
            float(count), device=device, dtype=dtype
        )
    return loss, diagnostics
