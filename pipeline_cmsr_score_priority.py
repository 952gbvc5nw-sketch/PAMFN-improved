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
from models.cmsr import CMSRPretrainer, MODALITIES, RecoveryHead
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
    stable_seed,
    state_dict_sha256,
)


LAMBDA_REC = 0.1
RECOVERY_GRADIENT_CAP = 0.5
EPSILON = 1e-12
REPROBE_EPOCHS = 20
STAGE_C_MODES = ("score_only", "joint", "pcgrad", "norm_cap", "spca")
CHECKPOINT_METRIC_TOLERANCE = 1e-6


def _quality_signature(model_config):
    configuration = model_config.get("model_conf", {})
    weight = float(configuration.get("ordinal_prototype_weight", 0.0))
    return {
        "ordered": bool(weight > 0),
        "prototype_weight": weight,
        "prototype_dim": int(
            configuration.get("ordinal_prototype_dim", 128)
        ),
        "temperature": float(
            configuration.get("ordinal_prototype_temperature", 0.1)
        ),
        "order_margin": float(
            configuration.get("ordinal_prototype_order_margin", 0.1)
        ),
        "order_scale": float(
            configuration.get("ordinal_prototype_order_scale", 0.1)
        ),
    }


def _factorial_method(mode, quality_signature):
    ordered = bool(quality_signature["ordered"])
    if mode == "score_only":
        return "ordered" if ordered else "base"
    if mode == "norm_cap":
        return "ordered_cmsr" if ordered else "cmsr"
    return mode


def _base_model_config(model_config):
    configuration = copy.deepcopy(model_config)
    model = configuration.get("model_conf", {})
    model["ordinal_grade_weight"] = 0.0
    model["ordinal_coral_weight"] = 0.0
    model["ordinal_prototype_weight"] = 0.0
    model["ordinal_quality_thresholds"] = ()
    return configuration


def _stage_c_system(model_config, pretrain, seed, pamfn_state=None):
    """Build Stage C while isolating auxiliary initialization RNG.

    The ordinary base system is always constructed first, so the global RNG
    advances exactly as it does in historical Base/CMSR.  Ordered-only
    parameters are then constructed under a private RNG and the common PAMFN
    and CMSR state is copied from the base system.
    """
    signature = _quality_signature(model_config)
    if not signature["ordered"]:
        return _system_at_state(model_config, pretrain, pamfn_state)

    auxiliary_prefixes = (
        "quality_projector.", "quality_prototypes", "quality_axis",
        "ordinal_thresholds", "ordinal_grade_centers",
    )
    common_pamfn_state = pamfn_state
    has_auxiliary_state = bool(
        pamfn_state
        and any(name.startswith(auxiliary_prefixes) for name in pamfn_state)
    )
    if has_auxiliary_state:
        common_pamfn_state = {
            name: value for name, value in pamfn_state.items()
            if not name.startswith(auxiliary_prefixes)
        }
    base = _system_at_state(
        _base_model_config(model_config), pretrain, common_pamfn_state
    )
    common_state = _cpu_state_dict(base)
    task = model_config.get("model_conf", {}).get("dataset_name", "unknown")
    with isolated_rng(stable_seed(
            "ordered_cmsr_auxiliary_initialization", task, seed)):
        system = CMSRPretrainer(build_model(**model_config), "cmsr")
    incompatible = system.load_state_dict(common_state, strict=False)
    expected = {
        "pamfn.quality_prototypes",
        "pamfn.quality_axis",
        "pamfn.ordinal_thresholds",
        "pamfn.quality_projector.weight",
        "pamfn.quality_projector.bias",
    }
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise RuntimeError(
            "ORDERED_CMSR_STATE_LAYOUT_MISMATCH: missing={} unexpected={}"
            .format(
                sorted(incompatible.missing_keys),
                sorted(incompatible.unexpected_keys),
            )
        )
    if has_auxiliary_state:
        system.pamfn.load_state_dict(pamfn_state)
    del base
    return system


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
    dot = score_sq = recovery_sq = 0.0
    for score, recovery in zip(score_grads, recovery_grads):
        score, recovery = _zero_like_pair(score, recovery)
        if score is None:
            continue
        dot += float(torch.sum(score * recovery).item())
        score_sq += float(torch.sum(score ** 2).item())
        recovery_sq += float(torch.sum(recovery ** 2).item())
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


def combine_shared_gradients(
        score_grads, weighted_recovery_grads, mode,
        cap=RECOVERY_GRADIENT_CAP, epsilon=EPSILON):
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

    if mode in ("pcgrad", "spca") and raw["dot"] < 0:
        projection_triggered = True
        coefficient = raw["dot"] / (
            raw["score_norm"] ** 2 + epsilon
        )
        used = [
            None if recovery is None else recovery - coefficient * score
            for score, recovery in zip(raw_score, used)
        ]

    projected = gradient_statistics(raw_score, used, epsilon)
    if mode in ("norm_cap", "spca"):
        limit = cap * raw["score_norm"]
        if projected["recovery_norm"] > limit:
            cap_triggered = True
            if raw["score_norm"] < epsilon:
                scale = 0.0
            else:
                scale = limit / (projected["recovery_norm"] + epsilon)
            used = [
                None if recovery is None else recovery * scale
                for recovery in used
            ]

    post = gradient_statistics(raw_score, used, epsilon)
    combined = [
        None if score is None else score + recovery
        for score, recovery in zip(raw_score, used)
    ]
    return combined, used, {
        "projection_triggered": projection_triggered,
        "cap_triggered": cap_triggered,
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


def _build_stage_c_loaders(dataset_config, generator_seed=None):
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
    generator = None
    if generator_seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(generator_seed))
    return (
        DataLoader(
            train, batch_size=dataset_config["batch_size"], shuffle=True,
            pin_memory=False, num_workers=dataset_config["num_workers"],
            generator=generator,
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
    system = _stage_c_system(
        model_config, pretrain, seed, pamfn_state
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system.requires_grad_(False)
    system.to(device).eval()
    batch = next(iter(loader))
    inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(batch, device)
    rows = []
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
    system.recovery_heads.load_state_dict(fixed_decoder_state)
    system.eval()
    inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(batch, device)
    losses = []
    with torch.no_grad():
        for modality in MODALITIES:
            result = system(
                inputs, valid_mask, sample_ids, task, seed, 0, 0,
                target_modality=modality,
            )
            losses.append(float(result["loss"].item()))
    system.recovery_heads.load_state_dict(online_state)
    if was_training:
        system.train()
        system.target_embeddings.eval()
    return float(np.mean(losses))


def _stage_c_checkpoint(
        system, optimizer, scheduler, epoch, histories, best,
        trace, data_trace, task, seed, mode, pretrain_hash,
        quality_signature, factorial, loader_generator_state):
    return {
        "task": task,
        "seed": int(seed),
        "mode": mode,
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
        "data_trace": data_trace,
        "pretrain_checkpoint_hash": pretrain_hash,
        "lambda_rec": LAMBDA_REC,
        "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
        "epsilon": EPSILON,
        "quality_signature": quality_signature,
        "factorial": bool(factorial),
        "loader_generator_state": loader_generator_state,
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
        factorial=False, log_func=None):
    """Run one score-only or CMSR score-priority Legacy experiment."""
    if mode not in STAGE_C_MODES:
        raise ValueError("unknown Stage-C mode: " + str(mode))
    if max_optimizer_steps not in (0, 2):
        raise ValueError("Stage-C smoke is fixed at zero or two steps")
    log_func = log_func or print
    task = dataset_config["dataset_name"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recovery_active = mode != "score_only"
    quality_signature = _quality_signature(model_config)
    factorial_method = _factorial_method(mode, quality_signature)
    setup_seed(seed)
    train_loader, test_loader = _build_stage_c_loaders(
        dataset_config,
        generator_seed=(
            stable_seed("ordered_cmsr_loader", task, seed)
            if factorial else None
        ),
    )
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr"
    )
    system = _stage_c_system(
        model_config,
        pretrain,
        seed,
        pretrain["supervised_pamfn_state_dict"],
    )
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
    common_initial_state_hash = state_dict_sha256(
        system.pamfn.state_dict(),
        include=lambda name: not name.startswith((
            "quality_projector.", "quality_prototypes", "quality_axis",
            "ordinal_thresholds",
        )),
    )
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
    data_trace = hashlib.sha256(
        ("ordered-cmsr-data:" + task + ":" + str(seed)).encode("utf-8")
    ).hexdigest()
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
            "epsilon": EPSILON,
            "quality_signature": quality_signature,
            "factorial": bool(factorial),
        }
        for field, value in expected.items():
            observed = checkpoint.get(field)
            if field == "quality_signature" and observed is None:
                observed = _quality_signature(
                    _base_model_config(model_config)
                )
            if field == "factorial" and observed is None:
                observed = False
            if observed != value:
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
        data_trace = checkpoint.get("data_trace", data_trace)
        if factorial:
            loader_state = checkpoint.get("loader_generator_state")
            if loader_state is None or train_loader.generator is None:
                raise RuntimeError(
                    "ORDERED_CMSR_RESUME_LOADER_STATE_MISSING"
                )
            train_loader.generator.set_state(loader_state)
        start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint["rng_state"])
        log_func("CMSR Stage C exact resume from epoch {}".format(start_epoch))

    started = time.time()
    for epoch in range(start_epoch, epoch_num):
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
            score_rng = (
                isolated_rng(stable_seed(
                    "ordered_cmsr_score_forward", task, seed,
                    epoch, batch_index,
                ))
                if factorial else contextlib.nullcontext()
            )
            with score_rng:
                prediction, information = system.pamfn(inputs)
            score_components = system.pamfn.call_training_loss_components(
                prediction, labels, **information
            )
            score_loss = score_components["score_mse"]
            score_objective = score_components["objective"]
            prototype_loss = score_components.get("prototype_classification")
            order_loss = score_components.get("prototype_order")
            shared = roles["shared"]
            score_only = roles["score_only"]
            recovery_only = roles["recovery_only"]
            score_parameters = [row[1] for row in shared + score_only]
            score_all = torch.autograd.grad(
                score_objective, score_parameters, allow_unused=True
            )
            shared_score = score_all[:len(shared)]
            score_head_grads = score_all[len(shared):]

            if recovery_active:
                recovery_rng = (
                    isolated_rng(stable_seed(
                        "ordered_cmsr_recovery_forward", task, seed,
                        epoch, batch_index, modality,
                    ))
                    if factorial else contextlib.nullcontext()
                )
                with recovery_rng:
                    recovery = system(
                        inputs, valid_mask, sample_ids, task, seed,
                        epoch, batch_index, target_modality=modality,
                    )
                weighted_recovery_loss = LAMBDA_REC * recovery["loss"]
                recovery_parameters = [
                    row[1] for row in shared + recovery_only
                ]
                recovery_all = torch.autograd.grad(
                    weighted_recovery_loss, recovery_parameters,
                    allow_unused=True,
                )
                shared_recovery = recovery_all[:len(shared)]
                decoder_grads = recovery_all[len(shared):]
            else:
                zero = score_loss.detach() * 0.0
                recovery = {"loss": zero, "mask_trace": []}
                weighted_recovery_loss = zero
                shared_recovery = [None for _ in shared]
                decoder_grads = [None for _ in recovery_only]
            combined, used_recovery, diagnostic = combine_shared_gradients(
                shared_score, shared_recovery, mode
            )
            _require_finite(
                "CMSR_STAGE_C",
                [
                    score_loss.item(), score_objective.item(),
                    recovery["loss"].item(),
                ]
                + [
                    value.item() for value in (prototype_loss, order_loss)
                    if value is not None
                ]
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
                "score_objective": float(score_objective.item()),
                "prototype_classification": (
                    float(prototype_loss.item())
                    if prototype_loss is not None else 0.0
                ),
                "prototype_order": (
                    float(order_loss.item())
                    if order_loss is not None else 0.0
                ),
                "recovery_loss": float(recovery["loss"].item()),
                "weighted_recovery_loss": float(
                    weighted_recovery_loss.item()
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
            trace = _rolling_trace(trace, {
                "epoch": epoch,
                "batch": batch_index,
                "sample_ids": sample_ids,
                "crop_starts": metadata["crop_start"].tolist(),
                "modality": modality,
                "mask_trace": recovery["mask_trace"],
            })
            data_trace = _rolling_trace(data_trace, {
                "epoch": epoch,
                "batch": batch_index,
                "sample_ids": sample_ids,
                "crop_starts": metadata["crop_start"].tolist(),
            })
        if scheduler is not None:
            scheduler.step(epoch + 1)
        if factorial:
            with isolated_rng(stable_seed(
                    "ordered_cmsr_test", task, seed, epoch)):
                evaluation_rng_state = rng_state()
                test_result = test_epoch(
                    system.pamfn, test_loader, return_predictions=True
                )
        else:
            evaluation_rng_state = rng_state()
            test_result = test_epoch(
                system.pamfn, test_loader, return_predictions=True
            )
        test_coef, test_coef_defined = _stage_c_finite_coef(
            test_result["coef"]
        )
        audit_rng = (
            isolated_rng(stable_seed(
                "ordered_cmsr_audit", task, seed, epoch
            ))
            if factorial else contextlib.nullcontext()
        )
        with audit_rng:
            audit_recovery_loss = _audit_loss_with_fixed_decoder(
                system, fixed_decoder_state, audit_batch, task, seed
            )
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
            "score_objective": float(np.mean([
                row["score_objective"] for row in epoch_rows
            ])),
            "prototype_classification": float(np.mean([
                row["prototype_classification"] for row in epoch_rows
            ])),
            "prototype_order": float(np.mean([
                row["prototype_order"] for row in epoch_rows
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
        _write_jsonl_atomic(output / "stage_c_history.jsonl", histories)
        _write_csv(
            output / "gradient_epochs" / "batch_{:04d}.csv".format(epoch),
            epoch_rows,
        )
        _write_csv(
            output / "gradient_epochs" / "module_{:04d}.csv".format(epoch),
            module_epoch_rows,
        )
        resume_payload = _stage_c_checkpoint(
            system, optimizer, scheduler, epoch, histories, best,
            trace, data_trace, task, seed, mode, pretrain_hash,
            quality_signature, factorial,
            (
                train_loader.generator.get_state()
                if train_loader.generator is not None else None
            ),
        )
        _save_torch_atomic(resume_payload, resume_path)
        log_func(
            "CMSRStageC[{}/{}] mode={} Score {:.6f} Obj {:.6f} "
            "Proto {:.4f} Order {:.4f} Rec {:.6f} "
            "Coef {:.2f} Avg {:.2f} Best {:.2f} Neg {:.1f}% "
            "Material {:.1f}% Project {:.1f}% Cap {:.1f}% "
            "RawRatio {:.3f} UsedRatio {:.3f} AuditRec {:.6f}".format(
                epoch, epoch_num, mode, summary["score_loss"],
                summary["score_objective"],
                summary["prototype_classification"],
                summary["prototype_order"],
                summary["recovery_loss"], summary["test_coef"],
                summary["average_coef"], summary["best_coef"],
                100 * summary["negative_sign_conflict_rate"],
                100 * summary["material_conflict_rate"],
                100 * summary["projection_trigger_rate"],
                100 * summary["cap_trigger_rate"],
                summary["raw_norm_ratio"], summary["used_norm_ratio"],
                summary["audit_recovery_loss"],
            )
        )
        if max_optimizer_steps:
            break

    if best["pamfn_state_dict"] is None:
        raise RuntimeError("CMSR_STAGE_C_BEST_CHECKPOINT_MISSING")
    reloaded = _stage_c_system(
        model_config,
        pretrain,
        seed,
        pretrain["supervised_pamfn_state_dict"],
    ).to(device)
    reloaded.load_state_dict(best["system_state_dict"])
    reload_state_difference = _state_dict_max_abs_difference(
        best["system_state_dict"], reloaded.state_dict()
    )
    best_evaluation_rng = best.get("evaluation_rng_state")
    if best_evaluation_rng is not None:
        current_rng = rng_state()
        try:
            restore_rng_state(best_evaluation_rng)
            reload_test = test_epoch(
                reloaded.pamfn, test_loader, return_predictions=True
            )
        finally:
            restore_rng_state(current_rng)
        reload_reference_metrics = best["same_checkpoint"]
        reload_reference_source = "captured_best_evaluation_rng"
    else:
        replay_seed = stable_seed(
            "cmsr_stage_c_checkpoint_reload", task, seed, mode
        )
        with isolated_rng(replay_seed):
            reference_test = test_epoch(
                reloaded.pamfn, test_loader, return_predictions=True
            )
        with isolated_rng(replay_seed):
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
        "factorial_method": factorial_method,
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
    retention_final = _fixed_audit_recovery(
        model_config, pretrain, final_state, dataset_config, audit_ids, seed
    )
    p0 = {row["target_modality"]: row for row in retention_p0}
    retention_rows = []
    for row in retention_final:
        baseline = p0[row["target_modality"]]
        retention_rows.append({
            "task": task,
            "seed": int(seed),
            "mode": mode,
            **row,
            "forget_final_percent": (
                (row["recovery_loss"] - baseline["recovery_loss"])
                / max(abs(baseline["recovery_loss"]), EPSILON) * 100.0
            ),
        })
    _write_csv(output / "recovery_retention.csv", retention_rows)
    aggregate_rows = list(histories)
    total_batches = sum(row["batch_count"] for row in aggregate_rows)
    result = {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "factorial_method": factorial_method,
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
        "common_initial_pamfn_hash": common_initial_state_hash,
        "pretrain_checkpoint_hash": pretrain_hash,
        "supervised_rolling_trace_hash": trace,
        "supervised_data_trace_hash": data_trace,
        "lambda_rec": LAMBDA_REC,
        "recovery_gradient_cap": RECOVERY_GRADIENT_CAP,
        "epsilon": EPSILON,
        "recovery_active": recovery_active,
        "quality_signature": quality_signature,
        "factorial": bool(factorial),
        "projection_trigger_rate": float(sum(
            row["projection_trigger_count"] for row in aggregate_rows
        ) / total_batches),
        "cap_trigger_rate": float(sum(
            row["cap_trigger_count"] for row in aggregate_rows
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
        "forget_final_percent": next(
            row["forget_final_percent"] for row in retention_rows
            if row["target_modality"] == "overall"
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
            "epsilon": EPSILON,
        }),
        **_git_snapshot(),
    }
    _write_json(output / "stage_c_result.json", result)
    return result
