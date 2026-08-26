"""CMSR forgetting audit and score-priority component ablations.

The module is intentionally isolated from the default PAMFN training path.
All scoring experiments retain the original Legacy train/test protocol.
"""

import contextlib
import copy
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import AQADataset, read_labels
from models.cmsr import MODALITIES, RecoveryHead
from pipeline import (
    _spearman,
    build_model,
    build_lr_scheduler,
    build_optimizer,
    setup_seed,
    test_epoch,
)
from pipeline_cmsr import (
    _feature_paths,
    _git_snapshot,
    _load_checkpoint,
    _modality_checkpoint_hashes,
    _prepare_pretrain_batch,
    _same_checkpoint_metrics,
)
from pipeline_cmsr_transfer import (
    TRANSFER_STATES,
    _audit_dataset,
    _cpu_state_dict,
    _load_and_validate_pretrain,
    _load_supervised_state,
    _read_audit_ids,
    _restore_buffers,
    _save_buffers,
    _system_at_state,
    parameter_role,
)
from utils.reproducibility import (
    canonical_hash,
    file_sha256,
    isolated_rng,
    restore_rng_state,
    rng_state,
    rng_state_sha256,
    rng_states_equal,
    stable_seed,
    state_dict_sha256,
)


LAMBDA_REC = 0.1
RECOVERY_GRADIENT_CAP = 0.5
EPSILON = 1e-12
REPROBE_EPOCHS = 20
STAGE_C_MODES = (
    "base", "pretrain_only", "joint", "pcgrad", "norm_cap", "spca",
    "static_matched",
)
CHECKPOINT_METRIC_TOLERANCE = 1e-6


def stage_c_uses_recovery(mode):
    if mode not in STAGE_C_MODES:
        raise ValueError("unknown score-priority mode: " + str(mode))
    return mode not in ("base", "pretrain_only")


@contextlib.contextmanager
def isolated_diagnostic_state(model, seed):
    """Keep a recovery/diagnostic forward from changing score state."""
    saved_rng = rng_state()
    saved_buffers = _save_buffers(model)
    try:
        with isolated_rng(seed):
            yield
    finally:
        _restore_buffers(model, saved_buffers)
        restore_rng_state(saved_rng)


def _stage_c_finite_coef(value):
    value = float(value)
    return (value, True) if np.isfinite(value) else (0.0, False)


def _stage_c_checkpoint_is_better(candidate, best):
    return (
        best["pamfn_state_dict"] is None
        or float(candidate) > float(best["coef"])
    )


def _stage_c_same_checkpoint_metrics(predictions, labels):
    metrics = _same_checkpoint_metrics(predictions, labels)
    metrics["srcc"], metrics["srcc_defined"] = _stage_c_finite_coef(
        metrics["srcc"]
    )
    return metrics


def _state_dict_max_abs_difference(expected, actual):
    if set(expected) != set(actual):
        raise RuntimeError("CMSR_STAGE_C_CHECKPOINT_STATE_KEYS_MISMATCH")
    maximum = 0.0
    for name, expected_value in expected.items():
        actual_value = actual[name].detach().cpu()
        expected_value = expected_value.detach().cpu()
        if (
                expected_value.shape != actual_value.shape
                or expected_value.dtype != actual_value.dtype):
            raise RuntimeError(
                "CMSR_STAGE_C_CHECKPOINT_STATE_LAYOUT_MISMATCH: " + name
            )
        if expected_value.numel():
            difference = torch.max(torch.abs(
                expected_value.to(torch.float64)
                - actual_value.to(torch.float64)
            )).item()
            maximum = max(maximum, float(difference))
    return maximum


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    raise TypeError(
        "Object of type {} is not JSON serializable".format(
            type(value).__name__
        )
    )


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def _write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _require_finite(context, values):
    if not all(math.isfinite(float(value)) for value in values):
        raise RuntimeError(context + "_NAN_OR_INF")


def _zero_like_pair(score, recovery):
    if score is None and recovery is None:
        return None, None
    if score is None:
        score = torch.zeros_like(recovery)
    if recovery is None:
        recovery = torch.zeros_like(score)
    return score, recovery


def gradient_statistics(score_grads, recovery_grads, epsilon=EPSILON):
    """Return global metrics for already-weighted recovery gradients."""
    totals = None
    for score, recovery in zip(score_grads, recovery_grads):
        score, recovery = _zero_like_pair(score, recovery)
        if score is None:
            continue
        current = torch.stack((
            torch.sum(score * recovery),
            torch.sum(score ** 2),
            torch.sum(recovery ** 2),
        )).to(dtype=torch.float64)
        totals = current if totals is None else totals + current
    if totals is None:
        dot = score_sq = recovery_sq = 0.0
    else:
        dot, score_sq, recovery_sq = (
            float(value) for value in totals.detach().cpu().tolist()
        )
    score_norm = math.sqrt(score_sq)
    recovery_norm = math.sqrt(recovery_sq)
    cosine = dot / (score_norm * recovery_norm + epsilon)
    norm_ratio = recovery_norm / (score_norm + epsilon)
    harm_ratio = max(0.0, -dot) / (score_sq + epsilon)
    return {
        "dot": dot,
        "score_norm": score_norm,
        "recovery_norm": recovery_norm,
        "cosine": cosine,
        "norm_ratio": norm_ratio,
        "harm_ratio": harm_ratio,
        "negative_sign_conflict": bool(dot < 0),
        "material_conflict": bool(dot < 0 and harm_ratio >= 0.05),
    }


def norm_cap_scale(score_norm, recovery_norm,
                   cap=RECOVERY_GRADIENT_CAP, epsilon=EPSILON):
    """Return the scalar applied to an already weighted recovery gradient."""
    score_norm = float(score_norm)
    recovery_norm = float(recovery_norm)
    if recovery_norm <= cap * score_norm:
        return 1.0
    if score_norm < epsilon:
        return 0.0
    return min(1.0, cap * score_norm / (recovery_norm + epsilon))


def _scaled_gradient_statistics(stats, scale, epsilon=EPSILON):
    scale = float(scale)
    dot = stats["dot"] * scale
    score_norm = stats["score_norm"]
    recovery_norm = stats["recovery_norm"] * abs(scale)
    score_sq = score_norm ** 2
    cosine = dot / (score_norm * recovery_norm + epsilon)
    harm_ratio = max(0.0, -dot) / (score_sq + epsilon)
    return {
        "dot": dot,
        "score_norm": score_norm,
        "recovery_norm": recovery_norm,
        "cosine": cosine,
        "norm_ratio": recovery_norm / (score_norm + epsilon),
        "harm_ratio": harm_ratio,
        "negative_sign_conflict": bool(dot < 0),
        "material_conflict": bool(dot < 0 and harm_ratio >= 0.05),
    }


def combine_shared_gradients(
        score_grads, weighted_recovery_grads, mode,
        cap=RECOVERY_GRADIENT_CAP, epsilon=EPSILON,
        static_scale=None):
    """Combine shared gradients without concatenating a large vector."""
    if mode not in STAGE_C_MODES:
        raise ValueError("unknown score-priority mode: " + str(mode))
    pairs = [
        _zero_like_pair(score, recovery)
        for score, recovery in zip(score_grads, weighted_recovery_grads)
    ]
    raw_score = [pair[0] for pair in pairs]
    raw_recovery = [pair[1] for pair in pairs]
    raw = gradient_statistics(raw_score, raw_recovery, epsilon)
    used = [
        None if recovery is None else recovery.clone()
        for recovery in raw_recovery
    ]
    projection_triggered = False
    cap_triggered = False
    applied_scale = 1.0

    if mode == "static_matched":
        if static_scale is None or not 0.0 < float(static_scale) <= 1.0:
            raise ValueError("static_matched requires static_scale in (0, 1]")
        applied_scale = float(static_scale)
        used = [
            None if recovery is None else recovery * applied_scale
            for recovery in used
        ]

    if mode in ("pcgrad", "spca") and raw["dot"] < 0:
        projection_triggered = True
        coefficient = raw["dot"] / (
            raw["score_norm"] ** 2 + epsilon
        )
        used = [
            None if recovery is None else recovery - coefficient * score
            for score, recovery in zip(raw_score, used)
        ]

    if mode == "static_matched":
        projected = _scaled_gradient_statistics(raw, applied_scale, epsilon)
    elif projection_triggered:
        projected = gradient_statistics(raw_score, used, epsilon)
    else:
        projected = raw
    if mode in ("norm_cap", "spca"):
        limit = cap * raw["score_norm"]
        if projected["recovery_norm"] > limit:
            cap_triggered = True
            applied_scale = norm_cap_scale(
                raw["score_norm"], projected["recovery_norm"], cap, epsilon
            )
            used = [
                None if recovery is None else recovery * applied_scale
                for recovery in used
            ]

    if cap_triggered:
        post = _scaled_gradient_statistics(projected, applied_scale, epsilon)
    else:
        post = projected
    combined = [
        None if score is None else score + recovery
        for score, recovery in zip(raw_score, used)
    ]
    return combined, used, {
        "projection_triggered": projection_triggered,
        "cap_triggered": cap_triggered,
        "cap_scale": applied_scale,
        "effective_lambda": LAMBDA_REC * applied_scale,
        "raw": raw,
        "post_projection": projected,
        "used": post,
    }


def _module_gradient_rows(
        score_grads, recovery_grads, names, groups, base=None):
    base = dict(base or {})
    rows = []
    for group in sorted(set(groups)):
        selected = [index for index, value in enumerate(groups) if value == group]
        stats = gradient_statistics(
            [score_grads[index] for index in selected],
            [recovery_grads[index] for index in selected],
        )
        rows.append({
            **base,
            "module_group": group,
            "parameter_count": len(selected),
            **stats,
        })
    return rows


def build_reprobe_split(task, seed=0):
    """Build the fixed official-train-only 80/20 stratified split."""
    rows = read_labels(task, True)
    values = np.asarray([label for _, label in rows], dtype=np.float64)
    thresholds = np.quantile(values, (0.25, 0.50, 0.75))
    grades = np.digitize(values, thresholds)
    holdout_count = int(round(len(rows) * 0.20))
    desired = np.bincount(grades, minlength=4) * 0.20
    allocations = np.floor(desired).astype(int)
    remainder = holdout_count - int(allocations.sum())
    order = np.argsort(-(desired - allocations), kind="stable")
    allocations[order[:remainder]] += 1
    holdout_indices = []
    for grade in range(4):
        indices = np.flatnonzero(grades == grade)
        random = np.random.RandomState(stable_seed(
            "cmsr_reprobe_split", task, seed, grade
        ))
        random.shuffle(indices)
        holdout_indices.extend(indices[:allocations[grade]].tolist())
    holdout = set(holdout_indices)
    train_ids = [row[0] for index, row in enumerate(rows) if index not in holdout]
    holdout_ids = [row[0] for index, row in enumerate(rows) if index in holdout]
    payload = {
        "task": task,
        "seed": int(seed),
        "source": "official_train_only",
        "stratification": "official_train_score_quartile",
        "train_ratio": 0.8,
        "holdout_ratio": 0.2,
        "thresholds": [float(value) for value in thresholds],
        "train_ids": train_ids,
        "holdout_ids": holdout_ids,
        "official_test_access_count": 0,
    }
    payload["split_hash"] = canonical_hash(payload)
    return payload


def _reprobe_dataset(dataset_config, sample_ids, seed):
    return AQADataset(
        dataset_name=dataset_config["dataset_name"],
        feat_dir=dataset_config["feat_dir"],
        rgb_feat=dataset_config["rgb_feat"],
        flow_feat=dataset_config["flow_feat"],
        audio_feat=dataset_config["audio_feat"],
        squeeze_rgb_feat="mean",
        segments=dataset_config.get("segments", -1),
        is_train=True,
        sample_ids=sample_ids,
        deterministic_crop_seed=seed,
        return_valid_mask=True,
        return_crop_metadata=True,
    )


def _canonical_decoder_state(system, task, seed):
    heads = {}
    with isolated_rng(stable_seed("cmsr_fresh_decoder", task, seed)):
        for modality, old_head in system.recovery_heads.items():
            input_dim = int(old_head.layers[1].in_features)
            target_dim = int(old_head.layers[-1].out_features)
            heads[modality] = RecoveryHead(input_dim, target_dim)
    module = nn.ModuleDict(heads)
    return copy.deepcopy(module.state_dict())


def _freeze_reprobe_encoder(system):
    system.requires_grad_(False)
    system.recovery_heads.requires_grad_(True)
    system.eval()
    system.recovery_heads.train()
    return system


def _decoder_optimizer(module, optimizer_config):
    config = dict(optimizer_config)
    config["reduce_fc_lr"] = False
    return build_optimizer(module, model_name=None, **config)


def _evaluate_fresh_decoder(
        system, loader, task, seed, epoch=0):
    totals = {
        modality: {"loss_sum": 0.0, "count": 0, "pred": [], "target": []}
        for modality in MODALITIES
    }
    system.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(
                batch, next(system.parameters()).device
            )
            for modality in MODALITIES:
                result = system(
                    inputs, valid_mask, sample_ids, task, seed,
                    epoch, batch_index, target_modality=modality,
                )
                mask = result["loss_mask"]
                count = int(mask.sum().item())
                totals[modality]["loss_sum"] += float(
                    result["loss"].item()
                ) * count
                totals[modality]["count"] += count
                totals[modality]["pred"].append(
                    torch.nn.functional.normalize(
                        result["prediction"][mask], dim=-1
                    ).cpu()
                )
                totals[modality]["target"].append(
                    torch.nn.functional.normalize(
                        result["target"][mask], dim=-1
                    ).cpu()
                )
    rows = []
    for modality, values in totals.items():
        prediction = torch.cat(values["pred"], dim=0)
        target = torch.cat(values["target"], dim=0)
        prediction_variance = float(
            prediction.var(dim=0, unbiased=False).mean().item()
        )
        target_variance = float(
            target.var(dim=0, unbiased=False).mean().item()
        )
        rows.append({
            "target_modality": modality,
            "recovery_loss": values["loss_sum"] / values["count"],
            "masked_positions": values["count"],
            "prediction_variance": prediction_variance,
            "target_variance": target_variance,
            "variance_ratio": prediction_variance / max(
                target_variance, EPSILON
            ),
        })
    rows.append({
        "target_modality": "overall",
        "recovery_loss": float(np.mean([
            row["recovery_loss"] for row in rows
        ])),
        "masked_positions": int(sum(
            row["masked_positions"] for row in rows
        )),
        "prediction_variance": float(np.mean([
            row["prediction_variance"] for row in rows
        ])),
        "target_variance": float(np.mean([
            row["target_variance"] for row in rows
        ])),
        "variance_ratio": float(np.mean([
            row["variance_ratio"] for row in rows
        ])),
    })
    return rows


def _fresh_reprobe_config_hash(
        model_config, optimizer_config, dataset_config, split_hash):
    return canonical_hash({
        "model": model_config,
        "optimizer": optimizer_config,
        "dataset": dataset_config,
        "reprobe_epochs": REPROBE_EPOCHS,
        "split_hash": split_hash,
    })


def go_fresh_decoder_reprobe(
        model_config, optimizer_config, dataset_config, output_dir,
        pretrain_checkpoint, supervised_best_checkpoint,
        supervised_final_checkpoint, seed=0, log_func=None):
    """Train identical fresh decoders on frozen P0/P1/P2 encoders."""
    log_func = log_func or print
    task = dataset_config["dataset_name"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    split = build_reprobe_split(task, seed)
    _write_json(output / "reprobe_split.json", split)
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr"
    )
    states = {
        "pretrain_final": None,
        "supervised_best": _load_supervised_state(
            supervised_best_checkpoint
        ),
        "supervised_final": _load_supervised_state(
            supervised_final_checkpoint
        ),
    }
    reference_system = _system_at_state(model_config, pretrain)
    canonical_decoder = _canonical_decoder_state(
        reference_system, task, seed
    )
    canonical_decoder_hash = state_dict_sha256(canonical_decoder)
    del reference_system
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    trace_hashes = {}

    for state_name in TRANSFER_STATES:
        setup_seed(seed)
        system = _system_at_state(
            model_config, pretrain, states[state_name]
        )
        system.recovery_heads.load_state_dict(canonical_decoder)
        _freeze_reprobe_encoder(system)
        system.to(device)
        optimizer = _decoder_optimizer(
            system.recovery_heads, optimizer_config
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=REPROBE_EPOCHS,
            eta_min=min(optimizer_config["lr"], 1e-6),
        )
        train_dataset = _reprobe_dataset(
            dataset_config, split["train_ids"], seed
        )
        holdout_dataset = _reprobe_dataset(
            dataset_config, split["holdout_ids"], seed
        )
        holdout_dataset.set_epoch(0)
        holdout_loader = DataLoader(
            holdout_dataset,
            batch_size=dataset_config["batch_size"],
            shuffle=False, pin_memory=False, num_workers=0,
        )
        trace_digest = hashlib.sha256()
        history = []
        for epoch in range(REPROBE_EPOCHS):
            train_dataset.set_epoch(epoch)
            order = np.random.RandomState(stable_seed(
                "cmsr_reprobe_order", task, seed, epoch
            )).permutation(len(train_dataset)).tolist()
            train_loader = DataLoader(
                train_dataset,
                batch_size=dataset_config["batch_size"],
                sampler=order, pin_memory=False, num_workers=0,
            )
            system.eval()
            system.recovery_heads.train()
            losses = []
            for batch_index, batch in enumerate(train_loader):
                inputs, valid_mask, sample_ids, metadata = (
                    _prepare_pretrain_batch(batch, device)
                )
                modality = MODALITIES[batch_index % len(MODALITIES)]
                result = system(
                    inputs, valid_mask, sample_ids, task, seed,
                    epoch, batch_index, target_modality=modality,
                )
                _require_finite(
                    "CMSR_FRESH_REPROBE", [result["loss"].item()]
                )
                optimizer.zero_grad()
                result["loss"].backward()
                optimizer.step()
                losses.append(float(result["loss"].item()))
                trace_digest.update(json.dumps({
                    "epoch": epoch,
                    "batch": batch_index,
                    "sample_ids": sample_ids,
                    "crop_starts": metadata["crop_start"].tolist(),
                    "modality": modality,
                    "mask_trace": result["mask_trace"],
                }, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            scheduler.step()
            history.append({
                "epoch": epoch,
                "train_recovery_loss": float(np.mean(losses)),
            })
        holdout_rows = _evaluate_fresh_decoder(
            system, holdout_loader, task, seed
        )
        for row in holdout_rows:
            all_rows.append({
                "task": task,
                "seed": int(seed),
                "state": state_name,
                "canonical_decoder_init_hash": canonical_decoder_hash,
                "split_hash": split["split_hash"],
                "official_test_access_count": 0,
                **row,
            })
        trace_hashes[state_name] = trace_digest.hexdigest()
        torch.save({
            "task": task,
            "seed": int(seed),
            "state": state_name,
            "decoder_state_dict": _cpu_state_dict(system.recovery_heads),
            "canonical_decoder_init_hash": canonical_decoder_hash,
            "split_hash": split["split_hash"],
            "history": history,
        }, output / (state_name + "_fresh_decoder.pt"))
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(set(trace_hashes.values())) != 1:
        raise RuntimeError("CMSR_FRESH_REPROBE_TRACE_MISMATCH")
    baseline = {
        row["target_modality"]: row["recovery_loss"]
        for row in all_rows if row["state"] == "pretrain_final"
    }
    for row in all_rows:
        base_loss = baseline[row["target_modality"]]
        row["fresh_forget_percent"] = (
            (row["recovery_loss"] - base_loss)
            / max(abs(base_loss), EPSILON) * 100.0
        )
        row["batch_mask_trace_hash"] = trace_hashes[row["state"]]
    _write_csv(output / "fresh_decoder_reprobe.csv", all_rows)
    result = {
        "task": task,
        "seed": int(seed),
        "reprobe_epochs": REPROBE_EPOCHS,
        "encoder_frozen": True,
        "official_test_access_count": 0,
        "canonical_decoder_init_hash": canonical_decoder_hash,
        "trace_hash": next(iter(trace_hashes.values())),
        "pretrain_checkpoint_hash": file_sha256(pretrain_checkpoint),
        "feature_hashes": {
            name: file_sha256(path)
            for name, path in _feature_paths(dataset_config).items()
        },
        "config_hash": _fresh_reprobe_config_hash(
            model_config, optimizer_config, dataset_config,
            split["split_hash"],
        ),
        **_git_snapshot(),
        "rows": all_rows,
    }
    _write_json(output / "fresh_decoder_reprobe.json", result)
    final_forget = next(
        row["fresh_forget_percent"] for row in all_rows
        if row["state"] == "supervised_final"
        and row["target_modality"] == "overall"
    )
    log_func(
        "CMSR fresh decoder {}: final forget={:+.2f}%".format(
            task, final_forget
        )
    )
    return result


def go_material_conflict_audit(
        model_config, dataset_config, output_dir, pretrain_checkpoint,
        supervised_best_checkpoint, supervised_final_checkpoint,
        seed=0, batch_count=20, log_func=None):
    """Audit material conflict using gradient(0.1 * recovery loss)."""
    if batch_count != 20:
        raise ValueError("material conflict audit requires exactly 20 batches")
    from pipeline_cmsr_transfer import _fixed_batches

    log_func = log_func or print
    task = dataset_config["dataset_name"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr"
    )
    states = {
        "pretrain_final": None,
        "supervised_best": _load_supervised_state(
            supervised_best_checkpoint
        ),
        "supervised_final": _load_supervised_state(
            supervised_final_checkpoint
        ),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_rows = []
    module_rows = []
    trace_hashes = {}
    for state_name in TRANSFER_STATES:
        system = _system_at_state(
            model_config, pretrain, states[state_name]
        ).to(device)
        system.train()
        named = [
            (name, parameter, parameter_role(name)[1])
            for name, parameter in system.named_parameters()
            if parameter.requires_grad and parameter_role(name)[0] == "shared"
        ]
        names = [row[0] for row in named]
        parameters = [row[1] for row in named]
        groups = [row[2] for row in named]
        trace = hashlib.sha256()
        for batch_index, diagnostic_epoch, batch in _fixed_batches(
                dataset_config, seed, batch_count):
            inputs, valid_mask, sample_ids, metadata = (
                _prepare_pretrain_batch(batch, device)
            )
            labels = batch[3].float().to(device).reshape(-1)
            modality = MODALITIES[batch_index % len(MODALITIES)]
            rng_seed = stable_seed(
                "cmsr_material_conflict", task, seed, batch_index
            )
            frozen_buffers = _save_buffers(system)
            with isolated_rng(rng_seed):
                prediction, _ = system.pamfn(inputs)
                score_loss = torch.mean(
                    (prediction.reshape(-1) - labels) ** 2
                )
            score_grads = torch.autograd.grad(
                score_loss, parameters, allow_unused=True
            )
            _restore_buffers(system, frozen_buffers)
            with isolated_rng(rng_seed):
                recovery = system(
                    inputs, valid_mask, sample_ids, task, seed,
                    diagnostic_epoch, batch_index,
                    target_modality=modality,
                )
                weighted_recovery_loss = LAMBDA_REC * recovery["loss"]
            recovery_grads = torch.autograd.grad(
                weighted_recovery_loss, parameters, allow_unused=True
            )
            _restore_buffers(system, frozen_buffers)
            stats = gradient_statistics(score_grads, recovery_grads)
            _require_finite(
                "CMSR_MATERIAL_CONFLICT",
                [score_loss.item(), recovery["loss"].item()]
                + [
                    stats[name] for name in (
                        "dot", "score_norm", "recovery_norm", "cosine",
                        "norm_ratio", "harm_ratio",
                    )
                ],
            )
            base = {
                "task": task,
                "seed": int(seed),
                "state": state_name,
                "batch_index": int(batch_index),
                "diagnostic_epoch": int(diagnostic_epoch),
                "target_modality": modality,
                "sample_count": len(sample_ids),
                "score_loss": float(score_loss.item()),
                "recovery_loss": float(recovery["loss"].item()),
                "weighted_recovery_loss": float(
                    weighted_recovery_loss.item()
                ),
                "lambda_rec": LAMBDA_REC,
            }
            batch_rows.append({**base, **stats})
            module_rows.extend(_module_gradient_rows(
                score_grads, recovery_grads, names, groups, base
            ))
            trace.update(json.dumps({
                "batch": batch_index,
                "epoch": diagnostic_epoch,
                "sample_ids": sample_ids,
                "crop_starts": metadata["crop_start"].tolist(),
                "modality": modality,
                "mask_trace": recovery["mask_trace"],
            }, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        trace_hashes[state_name] = trace.hexdigest()
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if len(set(trace_hashes.values())) != 1:
        raise RuntimeError("CMSR_MATERIAL_CONFLICT_TRACE_MISMATCH")
    for row in batch_rows:
        row["batch_trace_hash"] = trace_hashes[row["state"]]
    for row in module_rows:
        row["batch_trace_hash"] = trace_hashes[row["state"]]
    _write_csv(output / "material_conflict_per_batch.csv", batch_rows)
    _write_csv(output / "material_conflict_by_module.csv", module_rows)
    result = {
        "task": task,
        "seed": int(seed),
        "lambda_rec": LAMBDA_REC,
        "fixed_batch_count": int(batch_count),
        "trace_hash": next(iter(trace_hashes.values())),
        "pretrain_checkpoint_hash": file_sha256(pretrain_checkpoint),
        "feature_hashes": {
            name: file_sha256(path)
            for name, path in _feature_paths(dataset_config).items()
        },
        "config_hash": canonical_hash({
            "model": model_config,
            "dataset": dataset_config,
            "lambda_rec": LAMBDA_REC,
            "batch_count": batch_count,
        }),
        **_git_snapshot(),
        "rows": batch_rows,
    }
    _write_json(output / "material_conflict.json", result)
    final = [
        row for row in batch_rows if row["state"] == "supervised_final"
    ]
    log_func(
        "CMSR material conflict {}: material={:.1f}% norm median={:.3f}".format(
            task,
            100.0 * float(np.mean([
                row["material_conflict"] for row in final
            ])),
            float(np.median([row["norm_ratio"] for row in final])),
        )
    )
    return result


def _build_stage_c_loaders(dataset_config, train_generator=None):
    common = {
        "dataset_name": dataset_config["dataset_name"],
        "feat_dir": dataset_config["feat_dir"],
        "rgb_feat": dataset_config["rgb_feat"],
        "flow_feat": dataset_config["flow_feat"],
        "audio_feat": dataset_config["audio_feat"],
        "squeeze_rgb_feat": "mean",
        "segments": dataset_config.get("segments", -1),
        "return_valid_mask": True,
        "return_crop_metadata": True,
    }
    train = AQADataset(is_train=True, **common)
    test = AQADataset(is_train=False, **common)
    return (
        DataLoader(
            train, batch_size=dataset_config["batch_size"], shuffle=True,
            pin_memory=False, num_workers=dataset_config["num_workers"],
            generator=train_generator,
        ),
        DataLoader(
            test, batch_size=1, shuffle=False,
            pin_memory=False, num_workers=dataset_config["num_workers"],
        ),
    )


def _build_stage_c_optimizer(system, optimizer_config):
    trainable = [
        parameter for parameter in system.parameters()
        if parameter.requires_grad
    ]
    config = dict(optimizer_config)
    reduce_fc_lr = bool(config.pop("reduce_fc_lr", False))
    lr = config.pop("lr")
    optim = config.pop("optim")
    weight_decay = config.pop("weight_decay", None)
    if reduce_fc_lr:
        fc_ids = {id(value) for value in system.pamfn.fc.parameters()}
        groups = [
            {
                "params": [value for value in trainable if id(value) in fc_ids],
                "lr": lr * 0.1,
            },
            {"params": [value for value in trainable if id(value) not in fc_ids]},
        ]
    else:
        groups = trainable
    if optim == "Adam":
        return torch.optim.Adam(groups, lr=lr)
    if optim == "AdamW":
        return torch.optim.AdamW(groups, lr=lr)
    if optim == "SGD":
        return torch.optim.SGD(
            groups, lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    raise ValueError("unsupported optimizer: " + str(optim))


def _named_role_parameters(system):
    result = {"shared": [], "score_only": [], "recovery_only": []}
    for name, parameter in system.named_parameters():
        role, group = parameter_role(name)
        if role in result and parameter.requires_grad:
            result[role].append((name, parameter, group))
    return result


def _assign_gradients(named, gradients):
    for (_, parameter, _), gradient in zip(named, gradients):
        parameter.grad = None if gradient is None else gradient.detach().clone()


def _rolling_trace(previous, payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((previous + text).encode("utf-8")).hexdigest()


def _fixed_audit_recovery(
        model_config, pretrain, pamfn_state, dataset_config,
        audit_ids, seed):
    ids = _read_audit_ids(audit_ids, dataset_config["dataset_name"])
    dataset = _audit_dataset(dataset_config, ids["sample_ids"], seed)
    loader = DataLoader(
        dataset, batch_size=32, shuffle=False,
        pin_memory=False, num_workers=0,
    )
    system = _system_at_state(model_config, pretrain, pamfn_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system.requires_grad_(False)
    system.to(device).eval()
    batch = next(iter(loader))
    inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(batch, device)
    rows = []
    diagnostic_seed = stable_seed(
        "cmsr_retention_audit", dataset_config["dataset_name"], seed
    )
    with isolated_diagnostic_state(system, diagnostic_seed):
        with torch.no_grad():
            for modality in MODALITIES:
                result = system(
                    inputs, valid_mask, sample_ids,
                    dataset_config["dataset_name"], seed, 0, 0,
                    target_modality=modality,
                )
                rows.append({
                    "target_modality": modality,
                    "recovery_loss": float(result["loss"].item()),
                    "prediction_variance": float(
                        result["prediction_variance"].item()
                    ),
                    "target_variance": float(result["target_variance"].item()),
                })
    del system
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rows.append({
        "target_modality": "overall",
        "recovery_loss": float(np.mean([
            row["recovery_loss"] for row in rows
        ])),
        "prediction_variance": float(np.mean([
            row["prediction_variance"] for row in rows
        ])),
        "target_variance": float(np.mean([
            row["target_variance"] for row in rows
        ])),
    })
    return rows


def _audit_loss_with_fixed_decoder(
        system, fixed_decoder_state, batch, task, seed):
    """Evaluate the frozen P0 decoder without changing online optimizer state."""
    device = next(system.parameters()).device
    online_state = _cpu_state_dict(system.recovery_heads)
    was_training = system.training
    online_diagnostics = system.pamfn.cmsr_diagnostics
    try:
        system.recovery_heads.load_state_dict(fixed_decoder_state)
        system.pamfn.cmsr_diagnostics = True
        system.eval()
        inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(
            batch, device
        )
        losses = []
        diagnostic_seed = stable_seed(
            "cmsr_fixed_decoder_audit", task, seed
        )
        with isolated_diagnostic_state(system, diagnostic_seed):
            with torch.no_grad():
                for modality in MODALITIES:
                    result = system(
                        inputs, valid_mask, sample_ids, task, seed, 0, 0,
                        target_modality=modality,
                    )
                    losses.append(float(result["loss"].item()))
    finally:
        system.recovery_heads.load_state_dict(online_state)
        system.pamfn.cmsr_diagnostics = online_diagnostics
        if was_training:
            system.train()
            system.target_embeddings.eval()
    return float(np.mean(losses))


def _stage_c_checkpoint(
        system, optimizer, scheduler, epoch, histories, best,
        trace, task, seed, mode, pretrain_hash, static_scale,
        lightweight_logging, fairness_schedule, order_trace,
        crop_trace, mask_trace, score_rng_trace, cap_scale_trace,
        recovery_forward_count, source_commit):
    return {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "source_commit": source_commit,
        "epoch": int(epoch),
        "system_state_dict": _cpu_state_dict(system),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "rng_state": rng_state(),
        "histories": histories,
        "best": best,
        "rolling_trace": trace,
        "pretrain_checkpoint_hash": pretrain_hash,
        "lambda_rec": LAMBDA_REC,
        "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
        "static_scale": static_scale,
        "lightweight_logging": bool(lightweight_logging),
        "fairness_schedule": fairness_schedule,
        "supervised_order_trace": order_trace,
        "supervised_crop_trace": crop_trace,
        "recovery_mask_trace": mask_trace,
        "score_rng_trace": score_rng_trace,
        "cap_scale_trace": cap_scale_trace,
        "recovery_forward_count": int(recovery_forward_count),
        "epsilon": EPSILON,
    }


def _save_torch_atomic(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(str(temporary), str(path))


def _write_jsonl_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=_json_default) + "\n")
    os.replace(str(temporary), str(path))


def go_cmsr_score_priority_stage_c(
        model_config, optimizer_config, scheduler_config, dataset_config,
        epoch_num, mode, output_dir, pretrain_checkpoint, audit_ids,
        seed=0, clip_grad=False, max_optimizer_steps=0, resume=False,
        static_scale=None, lightweight_logging=False,
        fairness_reference="", log_func=None):
    """Run one Legacy CMSR control with a shared fairness RNG schedule."""
    if mode not in STAGE_C_MODES:
        raise ValueError("unknown Stage-C mode: " + str(mode))
    if max_optimizer_steps not in (0, 2):
        raise ValueError("Stage-C smoke is fixed at zero or two steps")
    if static_scale is not None:
        static_scale = float(static_scale)
        if not 0.0 < static_scale <= 1.0:
            raise ValueError("static_scale must be in (0, 1]")
    if mode == "static_matched" and static_scale is None:
        raise ValueError("static_matched requires a frozen static_scale")
    log_func = log_func or print
    task = dataset_config["dataset_name"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_snapshot = _git_snapshot()
    if run_snapshot["git_diff_stat"]:
        raise RuntimeError("CMSR_STAGE_C_DIRTY_SOURCE")
    setup_seed(seed)

    # Reconstruct the exact PAMFN initialization used before CMSR pretraining.
    # The dedicated loader generator starts from the post-model-init Legacy RNG
    # state, so recovery forwards cannot perturb later train sample order.
    fresh_pamfn = build_model(**model_config)
    fresh_pamfn_state = _cpu_state_dict(fresh_pamfn)
    original_initial_hash = state_dict_sha256(fresh_pamfn_state)
    initial_score_head_hash = state_dict_sha256(fresh_pamfn.fc.state_dict())
    fair_training_rng = rng_state()
    train_generator = torch.Generator()
    train_generator.set_state(fair_training_rng["torch"].clone())
    del fresh_pamfn
    train_loader, test_loader = _build_stage_c_loaders(
        dataset_config, train_generator=train_generator
    )
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr",
        require_manifest=True,
        feats=dataset_config.get("feats", 2),
        pretrain_epochs=1 if max_optimizer_steps else 50,
    )
    if pretrain.get("pretrain_initial_pamfn_hash") != original_initial_hash:
        raise RuntimeError("CMSR_STAGE_C_PRETRAIN_INITIALIZATION_MISMATCH")
    if state_dict_sha256(
            pretrain["initial_score_head_state_dict"]
            ) != initial_score_head_hash:
        raise RuntimeError("CMSR_STAGE_C_SCORE_HEAD_INITIALIZATION_MISMATCH")
    system = _system_at_state(model_config, pretrain)
    if mode == "base":
        system.pamfn.load_state_dict(fresh_pamfn_state)
    else:
        system.pamfn.load_state_dict(pretrain["supervised_pamfn_state_dict"])
    system.pamfn.cmsr_diagnostics = stage_c_uses_recovery(mode)
    for parameter in system.target_embeddings.parameters():
        parameter.requires_grad_(False)
    roles = _named_role_parameters(system)
    if not all(roles.values()):
        raise RuntimeError("CMSR_STAGE_C_PARAMETER_ROLE_EMPTY")
    optimizer = _build_stage_c_optimizer(system, optimizer_config)
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system.to(device)
    initial_state_hash = state_dict_sha256(system.pamfn.state_dict())
    fixed_decoder_state = {
        name[len("recovery_heads."):]: value.detach().cpu().clone()
        for name, value in pretrain["system_state_dict"].items()
        if name.startswith("recovery_heads.")
    }
    audit_payload = _read_audit_ids(audit_ids, task)
    audit_dataset = _audit_dataset(
        dataset_config, audit_payload["sample_ids"], seed
    )
    audit_loader = DataLoader(
        audit_dataset, batch_size=32, shuffle=False,
        pin_memory=False, num_workers=0,
    )
    audit_batch = next(iter(audit_loader))
    pretrain_hash = file_sha256(pretrain_checkpoint)
    fairness_reference_hash = None
    fairness_schedule_path = output / "fairness_rng_schedule.pt"
    if mode == "base":
        fairness_schedule = {
            "task": task,
            "seed": int(seed),
            "epoch_num": int(epoch_num),
            "train_rng_states": [],
            "evaluation_rng_states": [],
        }
        restore_rng_state(fair_training_rng)
    elif fairness_reference:
        fairness_reference = Path(fairness_reference)
        fairness_schedule = _load_checkpoint(fairness_reference)
        expected_fairness = {
            "task": task, "seed": int(seed), "epoch_num": int(epoch_num),
        }
        for field, value in expected_fairness.items():
            if fairness_schedule.get(field) != value:
                raise RuntimeError(
                    "CMSR_STAGE_C_FAIRNESS_REFERENCE_MISMATCH: " + field
                )
        if (
                len(fairness_schedule.get("train_rng_states", ()))
                != epoch_num
                or len(fairness_schedule.get("evaluation_rng_states", ()))
                != epoch_num):
            raise RuntimeError("CMSR_STAGE_C_FAIRNESS_REFERENCE_INCOMPLETE")
        fairness_reference_hash = file_sha256(fairness_reference)
    else:
        fairness_schedule = {
            "task": task,
            "seed": int(seed),
            "epoch_num": int(epoch_num),
            "train_rng_states": [],
            "evaluation_rng_states": [],
        }
    resume_path = output / "last_resume.pt"
    histories = []
    best = {
        "coef": 0.0,
        "avg_coef": 0.0,
        "min_loss_x100": 10.0,
        "min_avg_loss_x100": 10.0,
        "epoch": -1,
        "pamfn_state_dict": None,
        "system_state_dict": None,
        "same_checkpoint": None,
        "evaluation_rng_state": None,
    }
    trace = hashlib.sha256(
        ("cmsr-stage-c:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
    order_trace = hashlib.sha256(
        ("cmsr-order:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
    crop_trace = hashlib.sha256(
        ("cmsr-crop:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
    mask_trace = hashlib.sha256(
        ("cmsr-mask:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
    score_rng_trace = hashlib.sha256(
        ("cmsr-score-rng:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
    recovery_forward_count = 0
    cap_scale_trace = []
    start_epoch = 0
    if resume and resume_path.exists():
        checkpoint = _load_checkpoint(resume_path)
        expected = {
            "task": task,
            "seed": int(seed),
            "mode": mode,
            "pretrain_checkpoint_hash": pretrain_hash,
            "lambda_rec": LAMBDA_REC,
            "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
            "static_scale": static_scale,
            "lightweight_logging": bool(lightweight_logging),
            "epsilon": EPSILON,
            "source_commit": run_snapshot["git_commit"],
        }
        for field, value in expected.items():
            if checkpoint.get(field) != value:
                raise RuntimeError(
                    "CMSR_STAGE_C_RESUME_MISMATCH: " + field
                )
        system.load_state_dict(checkpoint["system_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        histories = list(checkpoint["histories"])
        best = checkpoint["best"]
        trace = checkpoint["rolling_trace"]
        fairness_schedule = checkpoint.get(
            "fairness_schedule", fairness_schedule
        )
        order_trace = checkpoint.get("supervised_order_trace", order_trace)
        crop_trace = checkpoint.get("supervised_crop_trace", crop_trace)
        mask_trace = checkpoint.get("recovery_mask_trace", mask_trace)
        score_rng_trace = checkpoint.get(
            "score_rng_trace", score_rng_trace
        )
        cap_scale_trace = list(checkpoint.get("cap_scale_trace", ()))
        recovery_forward_count = int(checkpoint.get(
            "recovery_forward_count", 0
        ))
        start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint["rng_state"])
        log_func("CMSR Stage C exact resume from epoch {}".format(start_epoch))

    audit_milestones = {
        max(0, int(math.ceil(epoch_num * fraction)) - 1)
        for fraction in (0.25, 0.50, 0.75, 1.00)
    }
    started = time.time()
    for epoch in range(start_epoch, epoch_num):
        if mode == "base":
            fairness_schedule["train_rng_states"].append({
                "global": rng_state(),
                "loader": train_generator.get_state().clone(),
            })
        elif fairness_reference_hash is not None:
            epoch_rng = fairness_schedule["train_rng_states"][epoch]
            restore_rng_state(epoch_rng["global"])
            train_generator.set_state(epoch_rng["loader"])
        system.train()
        system.target_embeddings.eval()
        set_epoch = getattr(train_loader.dataset, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)
        epoch_rows = []
        module_epoch_rows = []
        train_predictions = []
        train_labels = []
        step_count = 0
        for batch_index, batch in enumerate(train_loader):
            if max_optimizer_steps and step_count >= max_optimizer_steps:
                break
            inputs, valid_mask, sample_ids, metadata = (
                _prepare_pretrain_batch(batch, device)
            )
            labels = batch[3].float().to(device).reshape(-1)
            modality = MODALITIES[batch_index % len(MODALITIES)]
            prediction, _ = system.pamfn(inputs)
            score_loss = torch.mean(
                (prediction.reshape(-1) - labels) ** 2
            )
            shared = roles["shared"]
            score_only = roles["score_only"]
            recovery_only = roles["recovery_only"]
            score_parameters = [row[1] for row in shared + score_only]
            score_all = torch.autograd.grad(
                score_loss, score_parameters, allow_unused=True
            )
            shared_score = score_all[:len(shared)]
            score_head_grads = score_all[len(shared):]
            rng_after_score = rng_state()
            score_rng_trace = _rolling_trace(score_rng_trace, {
                "epoch": epoch,
                "batch": batch_index,
                "rng": rng_state_sha256(rng_after_score),
            })

            recovery_enabled = stage_c_uses_recovery(mode)
            if recovery_enabled:
                recovery_seed = stable_seed(
                    "cmsr_supervised_recovery", task, seed,
                    epoch, batch_index,
                )
                with isolated_diagnostic_state(system, recovery_seed):
                    recovery = system(
                        inputs, valid_mask, sample_ids, task, seed,
                        epoch, batch_index, target_modality=modality,
                    )
                    recovery_forward_count += 1
                    weighted_recovery_loss = LAMBDA_REC * recovery["loss"]
                    recovery_parameters = [
                        row[1] for row in shared + recovery_only
                    ]
                    recovery_all = torch.autograd.grad(
                        weighted_recovery_loss, recovery_parameters,
                        allow_unused=True,
                    )
                if max_optimizer_steps and not rng_states_equal(
                        rng_state(), rng_after_score):
                    raise RuntimeError(
                        "CMSR_RECOVERY_RNG_NONINTERFERENCE_FAILED"
                    )
                shared_recovery = recovery_all[:len(shared)]
                decoder_grads = recovery_all[len(shared):]
                combined, used_recovery, diagnostic = (
                    combine_shared_gradients(
                        shared_score, shared_recovery, mode,
                        static_scale=static_scale,
                    )
                )
                recovery_loss_value = float(recovery["loss"].item())
                weighted_recovery_loss_value = float(
                    weighted_recovery_loss.item()
                )
                current_mask_trace = recovery["mask_trace"]
            else:
                shared_recovery = [
                    None if value is None else torch.zeros_like(value)
                    for value in shared_score
                ]
                decoder_grads = [None] * len(recovery_only)
                combined = list(shared_score)
                used_recovery = list(shared_recovery)
                zero_stats = gradient_statistics(
                    shared_score, shared_recovery
                )
                diagnostic = {
                    "projection_triggered": False,
                    "cap_triggered": False,
                    "cap_scale": 0.0,
                    "effective_lambda": 0.0,
                    "raw": zero_stats,
                    "post_projection": zero_stats,
                    "used": zero_stats,
                }
                recovery_loss_value = 0.0
                weighted_recovery_loss_value = 0.0
                current_mask_trace = []
            _require_finite(
                "CMSR_STAGE_C",
                [score_loss.item(), recovery_loss_value]
                + [
                    diagnostic[variant][name]
                    for variant in ("raw", "post_projection", "used")
                    for name in (
                        "dot", "score_norm", "recovery_norm", "cosine",
                        "norm_ratio", "harm_ratio",
                    )
                ],
            )
            shared_names = [row[0] for row in shared]
            shared_groups = [row[2] for row in shared]
            module_base = {
                "task": task,
                "seed": int(seed),
                "mode": mode,
                "epoch": int(epoch),
                "batch_index": int(batch_index),
                "target_modality": modality,
            }
            if not lightweight_logging:
                module_epoch_rows.extend({
                    **row, "gradient_variant": "raw_weighted_recovery"
                } for row in _module_gradient_rows(
                    shared_score, shared_recovery,
                    shared_names, shared_groups, module_base,
                ))
                module_epoch_rows.extend({
                    **row, "gradient_variant": "used_recovery"
                } for row in _module_gradient_rows(
                    shared_score, used_recovery,
                    shared_names, shared_groups, module_base,
                ))

            optimizer.zero_grad()
            _assign_gradients(shared, combined)
            _assign_gradients(score_only, score_head_grads)
            _assign_gradients(recovery_only, decoder_grads)
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(system.parameters(), 2)
            optimizer.step()
            step_count += 1
            train_predictions.extend(
                prediction.detach().cpu().reshape(-1).tolist()
            )
            train_labels.extend(labels.detach().cpu().tolist())
            epoch_rows.append({
                "task": task,
                "seed": int(seed),
                "mode": mode,
                "epoch": int(epoch),
                "batch_index": int(batch_index),
                "target_modality": modality,
                "score_loss": float(score_loss.item()),
                "recovery_loss": recovery_loss_value,
                "weighted_recovery_loss": weighted_recovery_loss_value,
                "cap_scale": diagnostic["cap_scale"],
                "effective_lambda": diagnostic["effective_lambda"],
                "static_deviation_over_20pct": bool(
                    static_scale is not None
                    and abs(diagnostic["cap_scale"] - static_scale)
                    > 0.20 * static_scale
                ),
                "negative_sign_conflict": diagnostic["raw"][
                    "negative_sign_conflict"
                ],
                "material_conflict": diagnostic["raw"][
                    "material_conflict"
                ],
                "projection_triggered": diagnostic[
                    "projection_triggered"
                ],
                "cap_triggered": diagnostic["cap_triggered"],
                "score_grad_norm": diagnostic["raw"]["score_norm"],
                "raw_weighted_recovery_grad_norm": diagnostic["raw"][
                    "recovery_norm"
                ],
                "used_recovery_grad_norm": diagnostic["used"][
                    "recovery_norm"
                ],
                "raw_norm_ratio": diagnostic["raw"]["norm_ratio"],
                "used_norm_ratio": diagnostic["used"]["norm_ratio"],
                "raw_harm_ratio": diagnostic["raw"]["harm_ratio"],
                "post_projection_harm_ratio": diagnostic[
                    "post_projection"
                ]["harm_ratio"],
            })
            order_trace = _rolling_trace(order_trace, {
                "epoch": epoch, "batch": batch_index,
                "sample_ids": sample_ids,
            })
            crop_trace = _rolling_trace(crop_trace, {
                "epoch": epoch, "batch": batch_index,
                "crop_starts": metadata["crop_start"].tolist(),
            })
            if recovery_enabled:
                mask_trace = _rolling_trace(mask_trace, {
                    "epoch": epoch, "batch": batch_index,
                    "mask_trace": current_mask_trace,
                })
            trace = _rolling_trace(trace, {
                "epoch": epoch,
                "batch": batch_index,
                "sample_ids": sample_ids,
                "crop_starts": metadata["crop_start"].tolist(),
                "modality": modality,
                "mask_trace": current_mask_trace,
            })
        if scheduler is not None:
            scheduler.step(epoch + 1)
        if mode == "base":
            evaluation_rng_state = rng_state()
            fairness_schedule["evaluation_rng_states"].append(
                evaluation_rng_state
            )
            _save_torch_atomic(fairness_schedule, fairness_schedule_path)
            test_result = test_epoch(
                system.pamfn, test_loader, return_predictions=True
            )
        elif fairness_reference_hash is not None:
            evaluation_rng_state = fairness_schedule[
                "evaluation_rng_states"
            ][epoch]
            current_training_rng = rng_state()
            try:
                restore_rng_state(evaluation_rng_state)
                test_result = test_epoch(
                    system.pamfn, test_loader, return_predictions=True
                )
            finally:
                restore_rng_state(current_training_rng)
        else:
            evaluation_rng_state = rng_state()
            test_result = test_epoch(
                system.pamfn, test_loader, return_predictions=True
            )
        test_coef, test_coef_defined = _stage_c_finite_coef(
            test_result["coef"]
        )
        audit_recovery_loss = None
        if not lightweight_logging or epoch in audit_milestones:
            audit_rng = rng_state()
            try:
                audit_recovery_loss = _audit_loss_with_fixed_decoder(
                    system, fixed_decoder_state, audit_batch, task, seed
                )
            finally:
                restore_rng_state(audit_rng)
        recent_losses = [
            row["test_loss_x100"] for row in histories[-9:]
        ] + [test_result["loss_x100"]]
        recent_coefs = [
            row["test_coef"] for row in histories[-9:]
        ] + [test_coef]
        average_loss = float(np.mean(recent_losses))
        average_coef = float(np.mean(recent_coefs))
        best["avg_coef"] = max(float(best["avg_coef"]), average_coef)
        best["min_loss_x100"] = min(
            float(best["min_loss_x100"]), test_result["loss_x100"]
        )
        best["min_avg_loss_x100"] = min(
            float(best["min_avg_loss_x100"]), average_loss
        )
        is_best = _stage_c_checkpoint_is_better(test_coef, best)
        if is_best:
            best["coef"] = test_coef
            best["epoch"] = int(epoch)
            best["pamfn_state_dict"] = _cpu_state_dict(system.pamfn)
            best["system_state_dict"] = _cpu_state_dict(system)
            best["same_checkpoint"] = _stage_c_same_checkpoint_metrics(
                test_result["predictions"], test_result["labels"]
            )
            best["same_checkpoint"]["epoch"] = int(epoch)
            best["evaluation_rng_state"] = evaluation_rng_state
            _save_torch_atomic({
                "task": task,
                "seed": int(seed),
                "mode": mode,
                "epoch": int(epoch),
                "pamfn_state_dict": best["pamfn_state_dict"],
                "system_state_dict": best["system_state_dict"],
                "same_checkpoint": best["same_checkpoint"],
                "evaluation_rng_state": best["evaluation_rng_state"],
            }, output / "best_coef.pt")
        summary = {
            "task": task,
            "seed": int(seed),
            "mode": mode,
            "epoch": int(epoch),
            "optimizer_steps": int(step_count),
            "score_loss": float(np.mean([
                row["score_loss"] for row in epoch_rows
            ])),
            "recovery_loss": float(np.mean([
                row["recovery_loss"] for row in epoch_rows
            ])),
            "weighted_recovery_loss": float(np.mean([
                row["weighted_recovery_loss"] for row in epoch_rows
            ])),
            "negative_sign_conflict_rate": float(np.mean([
                row["negative_sign_conflict"] for row in epoch_rows
            ])),
            "material_conflict_rate": float(np.mean([
                row["material_conflict"] for row in epoch_rows
            ])),
            "projection_trigger_rate": float(np.mean([
                row["projection_triggered"] for row in epoch_rows
            ])),
            "cap_trigger_rate": float(np.mean([
                row["cap_triggered"] for row in epoch_rows
            ])),
            "score_grad_norm": float(np.mean([
                row["score_grad_norm"] for row in epoch_rows
            ])),
            "raw_weighted_recovery_grad_norm": float(np.mean([
                row["raw_weighted_recovery_grad_norm"] for row in epoch_rows
            ])),
            "used_recovery_grad_norm": float(np.mean([
                row["used_recovery_grad_norm"] for row in epoch_rows
            ])),
            "cap_scale_mean": float(np.mean([
                row["cap_scale"] for row in epoch_rows
            ])),
            "cap_scale_median": float(np.median([
                row["cap_scale"] for row in epoch_rows
            ])),
            "cap_scale_q25": float(np.quantile([
                row["cap_scale"] for row in epoch_rows
            ], 0.25)),
            "cap_scale_q75": float(np.quantile([
                row["cap_scale"] for row in epoch_rows
            ], 0.75)),
            "effective_lambda_mean": float(np.mean([
                row["effective_lambda"] for row in epoch_rows
            ])),
            "static_deviation_over_20pct_count": int(sum(
                row["static_deviation_over_20pct"] for row in epoch_rows
            )),
            "raw_norm_ratio": float(np.mean([
                row["raw_norm_ratio"] for row in epoch_rows
            ])),
            "used_norm_ratio": float(np.mean([
                row["used_norm_ratio"] for row in epoch_rows
            ])),
            "raw_harm_ratio": float(np.mean([
                row["raw_harm_ratio"] for row in epoch_rows
            ])),
            "post_projection_harm_ratio": float(np.mean([
                row["post_projection_harm_ratio"] for row in epoch_rows
            ])),
            "max_used_norm_ratio": float(max(
                row["used_norm_ratio"] for row in epoch_rows
            )),
            "max_post_projection_harm_ratio_on_conflict": float(max(
                [
                    row["post_projection_harm_ratio"] for row in epoch_rows
                    if row["negative_sign_conflict"]
                ] or [0.0]
            )),
            "batch_count": len(epoch_rows),
            "projection_trigger_count": int(sum(
                row["projection_triggered"] for row in epoch_rows
            )),
            "cap_trigger_count": int(sum(
                row["cap_triggered"] for row in epoch_rows
            )),
            "train_coef": _stage_c_finite_coef(
                _spearman(train_predictions, train_labels)
            )[0],
            "test_coef": test_coef,
            "test_coef_defined": test_coef_defined,
            "test_loss_x100": float(test_result["loss_x100"]),
            "test_prediction_std": float(test_result["prediction_std"]),
            "audit_recovery_loss": audit_recovery_loss,
            "average_coef": average_coef,
            "average_loss_x100": average_loss,
            "best_coef": float(best["coef"]),
            "best_avg_coef": float(best["avg_coef"]),
        }
        histories.append(summary)
        if mode == "norm_cap":
            cap_scale_trace.extend({
                "task": task,
                "seed": int(seed),
                "mode": mode,
                "epoch": int(row["epoch"]),
                "batch_index": int(row["batch_index"]),
                "cap_scale": float(row["cap_scale"]),
            } for row in epoch_rows)
        _write_jsonl_atomic(output / "stage_c_history.jsonl", histories)
        if not lightweight_logging:
            _write_csv(
                output / "gradient_epochs" /
                "batch_{:04d}.csv".format(epoch), epoch_rows,
            )
            _write_csv(
                output / "gradient_epochs" /
                "module_{:04d}.csv".format(epoch), module_epoch_rows,
            )
        resume_interval = 5 if task == "Ribbon" else 10
        if (
                (epoch + 1) % resume_interval == 0
                or epoch == epoch_num - 1
                or max_optimizer_steps):
            resume_payload = _stage_c_checkpoint(
                system, optimizer, scheduler, epoch, histories, best,
                trace, task, seed, mode, pretrain_hash, static_scale,
                lightweight_logging, fairness_schedule, order_trace,
                crop_trace, mask_trace, score_rng_trace, cap_scale_trace,
                recovery_forward_count,
                run_snapshot["git_commit"],
            )
            _save_torch_atomic(resume_payload, resume_path)
        audit_text = (
            "-" if audit_recovery_loss is None
            else "{:.6f}".format(audit_recovery_loss)
        )
        log_func(
            "CMSRStageC[{}/{}] mode={} Score {:.6f} Rec {:.6f} "
            "Coef {:.2f} Avg {:.2f} Best {:.2f} Neg {:.1f}% "
            "Material {:.1f}% Project {:.1f}% Cap {:.1f}% "
            "RawRatio {:.3f} UsedRatio {:.3f} Scale {:.4f} "
            "EffLambda {:.6f} AuditRec {}".format(
                epoch, epoch_num, mode, summary["score_loss"],
                summary["recovery_loss"], summary["test_coef"],
                summary["average_coef"], summary["best_coef"],
                100 * summary["negative_sign_conflict_rate"],
                100 * summary["material_conflict_rate"],
                100 * summary["projection_trigger_rate"],
                100 * summary["cap_trigger_rate"],
                summary["raw_norm_ratio"], summary["used_norm_ratio"],
                summary["cap_scale_mean"],
                summary["effective_lambda_mean"], audit_text,
            )
        )
        if max_optimizer_steps:
            break

    if best["pamfn_state_dict"] is None:
        raise RuntimeError("CMSR_STAGE_C_BEST_CHECKPOINT_MISSING")
    reloaded = _system_at_state(model_config, pretrain).to(device)
    reloaded.load_state_dict(best["system_state_dict"])
    reloaded.pamfn.cmsr_diagnostics = stage_c_uses_recovery(mode)
    reload_state_difference = _state_dict_max_abs_difference(
        best["system_state_dict"], reloaded.state_dict()
    )
    best_evaluation_rng = best.get("evaluation_rng_state")
    if best_evaluation_rng is not None:
        current_rng = rng_state()
        reload_buffers = _save_buffers(reloaded)
        try:
            restore_rng_state(best_evaluation_rng)
            reload_test = test_epoch(
                reloaded.pamfn, test_loader, return_predictions=True
            )
        finally:
            _restore_buffers(reloaded, reload_buffers)
            restore_rng_state(current_rng)
        reload_reference_metrics = best["same_checkpoint"]
        reload_reference_source = "captured_best_evaluation_rng"
    else:
        replay_seed = stable_seed(
            "cmsr_stage_c_checkpoint_reload", task, seed, mode
        )
        with isolated_diagnostic_state(reloaded, replay_seed):
            reference_test = test_epoch(
                reloaded.pamfn, test_loader, return_predictions=True
            )
        with isolated_diagnostic_state(reloaded, replay_seed):
            reload_test = test_epoch(
                reloaded.pamfn, test_loader, return_predictions=True
            )
        reload_reference_metrics = _stage_c_same_checkpoint_metrics(
            reference_test["predictions"], reference_test["labels"]
        )
        reload_reference_source = "fixed_rng_legacy_resume_fallback"
    reload_metrics = _stage_c_same_checkpoint_metrics(
        reload_test["predictions"], reload_test["labels"]
    )
    reload_metric_differences = {
        name: abs(
            float(reload_metrics[name])
            - float(reload_reference_metrics[name])
        )
        for name in (
            "srcc", "mse", "mae", "signed_bias", "prediction_std",
        )
    }
    reload_difference = max(reload_metric_differences.values())
    reload_diagnostic = {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "best_epoch": int(best["epoch"]),
        "state_dict_max_abs_difference": reload_state_difference,
        "metric_differences": reload_metric_differences,
        "metric_tolerance": CHECKPOINT_METRIC_TOLERANCE,
        "reference_source": reload_reference_source,
        "historical_best_metrics": best["same_checkpoint"],
        "reload_reference_metrics": reload_reference_metrics,
        "reload_metrics": reload_metrics,
        "passed": bool(
            reload_state_difference == 0.0
            and reload_difference <= CHECKPOINT_METRIC_TOLERANCE
        ),
    }
    _write_json(
        output / "checkpoint_reload_diagnostic.json",
        reload_diagnostic,
    )
    if reload_state_difference != 0.0:
        raise RuntimeError(
            "CMSR_STAGE_C_CHECKPOINT_STATE_MISMATCH: {:.3e}".format(
                reload_state_difference
            )
        )
    if reload_difference > CHECKPOINT_METRIC_TOLERANCE:
        raise RuntimeError(
            "CMSR_STAGE_C_CHECKPOINT_RELOAD_MISMATCH: {:.3e} {}".format(
                reload_difference, reload_metric_differences
            )
        )
    del reloaded
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    final_state = _cpu_state_dict(system.pamfn)
    _save_torch_atomic({
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "pamfn_state_dict": final_state,
        "system_state_dict": _cpu_state_dict(system),
    }, output / "final.pt")
    retention_p0 = _fixed_audit_recovery(
        model_config, pretrain, None, dataset_config, audit_ids, seed
    )
    retention_best = _fixed_audit_recovery(
        model_config, pretrain, best["pamfn_state_dict"],
        dataset_config, audit_ids, seed
    )
    retention_final = _fixed_audit_recovery(
        model_config, pretrain, final_state, dataset_config, audit_ids, seed
    )
    p0 = {row["target_modality"]: row for row in retention_p0}
    retention_rows = []
    for state_name, values in (
            ("best_coef", retention_best), ("final", retention_final)):
        for row in values:
            baseline = p0[row["target_modality"]]
            retention_rows.append({
                "task": task,
                "seed": int(seed),
                "mode": mode,
                "state": state_name,
                **row,
                "forget_percent": (
                    (row["recovery_loss"] - baseline["recovery_loss"])
                    / max(abs(baseline["recovery_loss"]), EPSILON) * 100.0
                ),
            })
    _write_csv(output / "recovery_retention.csv", retention_rows)
    aggregate_rows = list(histories)
    total_batches = sum(row["batch_count"] for row in aggregate_rows)
    if mode == "norm_cap":
        if len(cap_scale_trace) != total_batches:
            raise RuntimeError(
                "CMSR_CAP_SCALE_TRACE_INCOMPLETE: {} != {}".format(
                    len(cap_scale_trace), total_batches
                )
            )
        _write_csv(output / "cap_scale_trace.csv", cap_scale_trace)
    result = {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "evaluation_protocol": "legacy",
        "epoch_num": int(epoch_num),
        "smoke_optimizer_steps": int(max_optimizer_steps),
        "best_coef": float(best["coef"]),
        "best_avg_coef": float(best["avg_coef"]),
        "min_loss_x100": float(best["min_loss_x100"]),
        "min_avg_loss_x100": float(best["min_avg_loss_x100"]),
        "same_checkpoint": best["same_checkpoint"],
        "checkpoint_reload_max_metric_difference": reload_difference,
        "checkpoint_reload_metric_differences": reload_metric_differences,
        "checkpoint_reload_state_max_abs_difference": (
            reload_state_difference
        ),
        "checkpoint_reload_metric_tolerance": (
            CHECKPOINT_METRIC_TOLERANCE
        ),
        "checkpoint_reload_reference_source": reload_reference_source,
        "initial_pamfn_hash": initial_state_hash,
        "pretrain_initial_pamfn_hash": original_initial_hash,
        "initial_score_head_hash": initial_score_head_hash,
        "pretrain_checkpoint_hash": pretrain_hash,
        "pretrain_mask_trace_hash": pretrain.get("mask_trace_hash"),
        "fairness_reference_hash": (
            file_sha256(fairness_schedule_path)
            if mode == "base" else fairness_reference_hash
        ),
        "supervised_train_order_hash": order_trace,
        "supervised_crop_trace_hash": crop_trace,
        "supervised_score_rng_trace_hash": score_rng_trace,
        "supervised_recovery_mask_trace_hash": (
            mask_trace if recovery_forward_count else None
        ),
        "recovery_forward_count": int(recovery_forward_count),
        "supervised_rolling_trace_hash": trace,
        "lambda_rec": LAMBDA_REC,
        "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
        "static_scale": static_scale,
        "lightweight_logging": bool(lightweight_logging),
        "epsilon": EPSILON,
        "projection_trigger_rate": float(sum(
            row["projection_trigger_count"] for row in aggregate_rows
        ) / total_batches),
        "cap_trigger_rate": float(sum(
            row["cap_trigger_count"] for row in aggregate_rows
        ) / total_batches),
        "cap_scale_mean": float(np.average(
            [row["cap_scale_mean"] for row in aggregate_rows],
            weights=[row["batch_count"] for row in aggregate_rows],
        )),
        "cap_scale_median_of_epoch_medians": float(np.median([
            row["cap_scale_median"] for row in aggregate_rows
        ])),
        "cap_scale_exact_batch_median": (
            float(np.median([
                row["cap_scale"] for row in cap_scale_trace
            ])) if cap_scale_trace else 0.0
        ),
        "cap_scale_trace_count": len(cap_scale_trace),
        "cap_scale_trace_hash": canonical_hash(cap_scale_trace),
        "effective_lambda_mean": float(np.average(
            [row["effective_lambda_mean"] for row in aggregate_rows],
            weights=[row["batch_count"] for row in aggregate_rows],
        )),
        "static_deviation_over_20pct_rate": float(sum(
            row["static_deviation_over_20pct_count"]
            for row in aggregate_rows
        ) / total_batches),
        "negative_sign_conflict_rate": float(np.mean([
            row["negative_sign_conflict_rate"] for row in aggregate_rows
        ])),
        "material_conflict_rate": float(np.mean([
            row["material_conflict_rate"] for row in aggregate_rows
        ])),
        "raw_norm_ratio": float(np.mean([
            row["raw_norm_ratio"] for row in aggregate_rows
        ])),
        "used_norm_ratio": float(np.mean([
            row["used_norm_ratio"] for row in aggregate_rows
        ])),
        "post_projection_harm_ratio": float(np.mean([
            row["post_projection_harm_ratio"] for row in aggregate_rows
        ])),
        "max_used_norm_ratio": float(max(
            row["max_used_norm_ratio"] for row in aggregate_rows
        )),
        "max_post_projection_harm_ratio_on_conflict": float(max(
            row["max_post_projection_harm_ratio_on_conflict"]
            for row in aggregate_rows
        )),
        "forget_best_percent": next(
            row["forget_percent"] for row in retention_rows
            if row["state"] == "best_coef"
            and row["target_modality"] == "overall"
        ),
        "forget_final_percent": next(
            row["forget_percent"] for row in retention_rows
            if row["state"] == "final"
            and row["target_modality"] == "overall"
        ),
        "elapsed_seconds": time.time() - started,
        "trainable_parameter_count": int(sum(
            value.numel() for value in system.parameters()
            if value.requires_grad
        )),
        "decoder_parameter_count": int(sum(
            value.numel() for value in system.recovery_heads.parameters()
        )),
        "feature_hashes": {
            name: file_sha256(path)
            for name, path in _feature_paths(dataset_config).items()
        },
        "modality_checkpoint_hashes": _modality_checkpoint_hashes(
            model_config, task
        ),
        "config_hash": canonical_hash({
            "model": model_config,
            "optimizer": optimizer_config,
            "scheduler": scheduler_config,
            "dataset": dataset_config,
            "epoch_num": epoch_num,
            "mode": mode,
            "lambda_rec": LAMBDA_REC,
            "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
            "static_scale": static_scale,
            "lightweight_logging": bool(lightweight_logging),
            "epsilon": EPSILON,
        }),
        **run_snapshot,
    }
    _write_json(output / "stage_c_result.json", result)
    return result
