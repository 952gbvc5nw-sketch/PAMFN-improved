"""CMSR transfer diagnostics.

This module does not define a new scoring method.  It audits whether the
recovery representation survives supervised fine-tuning, whether it already
contains linearly usable score information, and whether recovery/scoring
gradients conflict on the original PAMFN encoder.
"""

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import AQADataset
from models.cmsr import CMSRPretrainer, MODALITIES
from pipeline import (
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
    train_loop,
)
from pipeline_cmsr import (
    _build_supervised_loaders,
    _load_checkpoint,
    _prepare_pretrain_batch,
    _same_checkpoint_metrics,
    validate_pretrain_manifest,
)
from utils.reproducibility import (
    isolated_rng,
    stable_seed,
    state_dict_sha256,
)


TRANSFER_STATES = ("pretrain_final", "supervised_best", "supervised_final")
FROZEN_ENCODERS = ("base", "temporal_recovery", "cmsr")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        "Object of type {} is not JSON serializable".format(
            type(value).__name__
        )
    )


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


def _cpu_state_dict(module):
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def _pamfn_state(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("pamfn_state_dict", "state_dict"):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def _encoder_hash(state):
    return state_dict_sha256(
        state, include=lambda name: not name.startswith("fc.")
    )


def _score_head_hash(state):
    return state_dict_sha256(
        state, include=lambda name: name.startswith("fc.")
    )


def _load_and_validate_pretrain(
        path, task, seed, mode="cmsr", require_manifest=False,
        feats=2, pretrain_epochs=50):
    checkpoint = _load_checkpoint(path)
    expected = {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "test_access_count": 0,
    }
    for field, value in expected.items():
        if checkpoint.get(field) != value:
            raise ValueError(
                "CMSR_TRANSFER_PRETRAIN_MISMATCH: {}".format(field)
            )
    required = (
        "system_state_dict",
        "supervised_pamfn_state_dict",
        "initial_score_head_state_dict",
    )
    missing = [field for field in required if field not in checkpoint]
    if missing:
        raise ValueError("CMSR_TRANSFER_PRETRAIN_MISSING: " + ",".join(missing))
    if require_manifest:
        validate_pretrain_manifest(
            checkpoint, task, seed, feats=feats,
            pretrain_epochs=pretrain_epochs,
        )
    return checkpoint


def _load_supervised_state(path):
    return _pamfn_state(_load_checkpoint(path))


def _freeze_encoder_forward_hook(module, inputs):
    del inputs
    if not module.training:
        return
    for name, child in module.named_children():
        if name != "fc":
            child.eval()
    module.fc.train(True)


def _snapshot_payload(model, task, seed, epoch, fraction):
    state = _cpu_state_dict(model)
    return {
        "task": task,
        "seed": int(seed),
        "epoch": int(epoch),
        "fraction": float(fraction),
        "pamfn_state_dict": state,
        "encoder_hash": _encoder_hash(state),
        "score_head_hash": _score_head_hash(state),
        "diagnostic_only": True,
    }


def go_cmsr_diagnostic_replay(
        model_config, optimizer_config, scheduler_config, dataset_config,
        epoch_num, output_dir, pretrain_checkpoint, historical_result,
        historical_best_checkpoint, seed=0, save_moniter="",
        clip_grad=False, log_func=None):
    """Exactly replay CMSR-v1 scoring and retain diagnostic snapshots."""
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    task = dataset_config["dataset_name"]
    setup_seed(seed)
    train_loader, test_loader = _build_supervised_loaders(dataset_config)
    model = build_model(**model_config)
    initial_pamfn_hash = state_dict_sha256(model.state_dict())
    initial_score_hash = state_dict_sha256(model.fc.state_dict())
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr"
    )
    model.load_state_dict(pretrain["supervised_pamfn_state_dict"])
    if pretrain.get("pretrain_initial_pamfn_hash") != initial_pamfn_hash:
        raise RuntimeError("CMSR_TRANSFER_REPLAY_INITIAL_MODEL_MISMATCH")
    if state_dict_sha256(model.fc.state_dict()) != initial_score_hash:
        raise RuntimeError("CMSR_TRANSFER_REPLAY_SCORE_HEAD_MISMATCH")

    optimizer = build_optimizer(
        model, model_name=model_config["model_name"], **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    order_digest = hashlib.sha256()
    crop_digest = hashlib.sha256()
    best_observation = {}

    def trace_callback(epoch, metadata, dataset):
        del dataset
        sample_ids = list(metadata["sample_id"])
        crop_starts = metadata["crop_start"].tolist()
        order_digest.update("\n".join(sample_ids).encode("utf-8"))
        crop_digest.update("\n".join(
            "{}:{}:{}".format(epoch, sample_id, int(start))
            for sample_id, start in zip(sample_ids, crop_starts)
        ).encode("utf-8"))

    def best_callback(epoch, test_result):
        best_observation.clear()
        best_observation.update({
            "epoch": int(epoch),
            "predictions": list(test_result["predictions"]),
            "labels": list(test_result["labels"]),
        })

    milestones = {
        max(0, int(math.ceil(epoch_num * 0.25)) - 1): ("replay_25.pt", 0.25),
        max(0, int(math.ceil(epoch_num * 0.50)) - 1): ("replay_50.pt", 0.50),
        epoch_num - 1: ("replay_final.pt", 1.00),
    }

    def epoch_callback(epoch, current_model, test_result):
        del test_result
        if epoch not in milestones:
            return
        filename, fraction = milestones[epoch]
        torch.save(
            _snapshot_payload(
                current_model, task, seed, epoch, fraction
            ),
            output / filename,
        )

    replay_best_path = output / "replay_best.pt"
    results = train_loop(
        model, optimizer, scheduler, train_loader, test_loader,
        epoch_num=epoch_num,
        save_final_model=str(replay_best_path),
        save_moniter=save_moniter,
        log_func=log_func,
        clip_grad=clip_grad,
        trace_callback=trace_callback,
        best_metric_callback=best_callback,
        epoch_end_callback=epoch_callback,
    )
    if not best_observation:
        raise RuntimeError("CMSR_TRANSFER_REPLAY_BEST_MISSING")

    history = json.loads(Path(historical_result).read_text(encoding="utf-8"))
    historical_best = _load_supervised_state(historical_best_checkpoint)
    replay_best = _load_supervised_state(replay_best_path)
    checks = {
        "task": history.get("task") == task,
        "seed": int(history.get("seed", -1)) == int(seed),
        "epoch_num": int(history.get("epoch_num", -1)) == int(epoch_num),
        "train_order_hash": (
            history.get("supervised_train_order_hash")
            == order_digest.hexdigest()
        ),
        "crop_trace_hash": (
            history.get("supervised_crop_trace_hash")
            == crop_digest.hexdigest()
        ),
        "best_coef": abs(float(history.get("best_coef")) - results[1]) <= 1e-8,
        "best_avg_coef": (
            abs(float(history.get("best_avg_coef")) - results[0]) <= 1e-8
        ),
        "best_state_hash": (
            state_dict_sha256(historical_best)
            == state_dict_sha256(replay_best)
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "task": task,
        "seed": int(seed),
        "diagnostic_only": True,
        "historical_result": str(historical_result),
        "historical_best_checkpoint": str(historical_best_checkpoint),
        "best_coef": float(results[1]),
        "best_avg_coef": float(results[0]),
        "supervised_train_order_hash": order_digest.hexdigest(),
        "supervised_crop_trace_hash": crop_digest.hexdigest(),
        "checks": checks,
        "exact_replay": bool(all(checks.values())),
    }
    (output / "replay_result.json").write_text(
        json.dumps(result, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    if not result["exact_replay"]:
        raise RuntimeError("CMSR_TRANSFER_EXACT_REPLAY_FAILED")
    return result


def go_cmsr_frozen_score_probe(
        model_config, optimizer_config, scheduler_config, dataset_config,
        epoch_num, encoder_mode, output_dir, seed=0,
        encoder_checkpoint="", save_moniter="", clip_grad=False,
        log_func=None):
    """Freeze the encoder and train only the untouched PAMFN score head."""
    if encoder_mode not in FROZEN_ENCODERS:
        raise ValueError("unknown frozen encoder mode")
    if encoder_mode != "base" and not encoder_checkpoint:
        raise ValueError("frozen pretrain encoder checkpoint is required")
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    task = dataset_config["dataset_name"]
    setup_seed(seed)
    train_loader, test_loader = _build_supervised_loaders(dataset_config)
    model = build_model(**model_config)
    initial_pamfn_hash = state_dict_sha256(model.state_dict())
    initial_score_hash = state_dict_sha256(model.fc.state_dict())
    initial_encoder_hash = _encoder_hash(model.state_dict())
    pretrain_trace = None
    if encoder_mode != "base":
        pretrain_mode = (
            "temporal_masked_recovery"
            if encoder_mode == "temporal_recovery" else "cmsr"
        )
        checkpoint = _load_and_validate_pretrain(
            encoder_checkpoint, task, seed, pretrain_mode
        )
        if checkpoint.get("pretrain_initial_pamfn_hash") != initial_pamfn_hash:
            raise RuntimeError("CMSR_TRANSFER_FROZEN_INITIAL_MODEL_MISMATCH")
        model.load_state_dict(checkpoint["supervised_pamfn_state_dict"])
        pretrain_trace = {
            "checkpoint": str(encoder_checkpoint),
            "mask_trace_hash": checkpoint.get("mask_trace_hash", ""),
        }
    if state_dict_sha256(model.fc.state_dict()) != initial_score_hash:
        raise RuntimeError("CMSR_TRANSFER_FROZEN_SCORE_HEAD_MISMATCH")

    loaded_encoder_hash = _encoder_hash(model.state_dict())
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    model.register_forward_pre_hook(_freeze_encoder_forward_hook)
    trainable_names = [
        name for name, value in model.named_parameters()
        if value.requires_grad
    ]
    if not trainable_names or not all(
            name.startswith("fc.") for name in trainable_names):
        raise RuntimeError("CMSR_TRANSFER_FROZEN_PARAMETER_LEAK")

    optimizer = build_optimizer(
        model, model_name=model_config["model_name"], **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_observation = {}
    order_digest = hashlib.sha256()
    crop_digest = hashlib.sha256()

    def trace_callback(epoch, metadata, dataset):
        del dataset
        sample_ids = list(metadata["sample_id"])
        crop_starts = metadata["crop_start"].tolist()
        order_digest.update("\n".join(sample_ids).encode("utf-8"))
        crop_digest.update("\n".join(
            "{}:{}:{}".format(epoch, sample_id, int(start))
            for sample_id, start in zip(sample_ids, crop_starts)
        ).encode("utf-8"))

    def best_callback(epoch, test_result):
        best_observation.clear()
        best_observation.update({
            "epoch": int(epoch),
            "predictions": list(test_result["predictions"]),
            "labels": list(test_result["labels"]),
        })

    best_path = output / "best_coef.pt"
    results = train_loop(
        model, optimizer, scheduler, train_loader, test_loader,
        epoch_num=epoch_num,
        save_final_model=str(best_path),
        save_moniter=save_moniter,
        log_func=log_func,
        clip_grad=clip_grad,
        trace_callback=trace_callback,
        best_metric_callback=best_callback,
    )
    metrics = _same_checkpoint_metrics(
        best_observation["predictions"], best_observation["labels"]
    )
    metrics["epoch"] = int(best_observation["epoch"])
    result = {
        "task": task,
        "seed": int(seed),
        "encoder_mode": encoder_mode,
        "evaluation_protocol": "legacy",
        "epoch_num": int(epoch_num),
        "best_coef": float(results[1]),
        "best_avg_coef": float(results[0]),
        "same_checkpoint": metrics,
        "initial_pamfn_hash": initial_pamfn_hash,
        "initial_score_head_hash": initial_score_hash,
        "initial_encoder_hash": initial_encoder_hash,
        "loaded_encoder_hash": loaded_encoder_hash,
        "trained_encoder_hash": _encoder_hash(model.state_dict()),
        "supervised_train_order_hash": order_digest.hexdigest(),
        "supervised_crop_trace_hash": crop_digest.hexdigest(),
        "trainable_names": trainable_names,
        "trainable_parameters": int(sum(
            value.numel() for value in model.parameters()
            if value.requires_grad
        )),
        "pretrain_trace": pretrain_trace,
    }
    (output / "frozen_probe_result.json").write_text(
        json.dumps(result, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return result


def _audit_dataset(dataset_config, sample_ids, seed):
    dataset = AQADataset(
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
    dataset.set_epoch(0)
    return dataset


def _system_at_state(model_config, pretrain, pamfn_state=None):
    pamfn = build_model(**model_config)
    system = CMSRPretrainer(pamfn, "cmsr")
    system.load_state_dict(pretrain["system_state_dict"])
    if pamfn_state is not None:
        system.pamfn.load_state_dict(pamfn_state)
    return system


def _read_audit_ids(path, expected_task):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("task") != expected_task:
        raise ValueError("CMSR_TRANSFER_AUDIT_ID_TASK_MISMATCH")
    sample_ids = list(payload.get("sample_ids", ()))
    if len(sample_ids) != 32 or len(set(sample_ids)) != 32:
        raise ValueError("CMSR_TRANSFER_REQUIRES_32_UNIQUE_AUDIT_IDS")
    return payload


def go_cmsr_recovery_retention(
        model_config, dataset_config, output_dir, pretrain_checkpoint,
        supervised_best_checkpoint, supervised_final_checkpoint,
        audit_ids, seed=0, log_func=None):
    """Measure P0/P1/P2 recovery with one frozen decoder and target bank."""
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    task = dataset_config["dataset_name"]
    ids = _read_audit_ids(audit_ids, task)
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
    rows = []
    for state_name in TRANSFER_STATES:
        dataset = _audit_dataset(
            dataset_config, ids["sample_ids"], seed
        )
        loader = DataLoader(
            dataset, batch_size=32, shuffle=False,
            pin_memory=False, num_workers=0,
        )
        system = _system_at_state(
            model_config, pretrain, states[state_name]
        ).to(device)
        system.requires_grad_(False)
        system.eval()
        batch = next(iter(loader))
        inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(
            batch, device
        )
        modality_rows = []
        for modality in MODALITIES:
            with isolated_rng(stable_seed(
                    "cmsr_retention", task, seed, modality)):
                with torch.no_grad():
                    result = system(
                        inputs, valid_mask, sample_ids,
                        task, seed, 0, 0,
                        target_modality=modality,
                    )
            row = {
                "task": task,
                "seed": int(seed),
                "state": state_name,
                "target_modality": modality,
                "recovery_loss": float(result["loss"].item()),
                "prediction_variance": float(
                    result["prediction_variance"].item()
                ),
                "target_variance": float(
                    result["target_variance"].item()
                ),
                "sample_count": len(sample_ids),
                "audit_ids_hash": ids["sample_ids_hash"],
            }
            rows.append(row)
            modality_rows.append(row)
        rows.append({
            "task": task,
            "seed": int(seed),
            "state": state_name,
            "target_modality": "overall",
            "recovery_loss": float(np.mean([
                row["recovery_loss"] for row in modality_rows
            ])),
            "prediction_variance": float(np.mean([
                row["prediction_variance"] for row in modality_rows
            ])),
            "target_variance": float(np.mean([
                row["target_variance"] for row in modality_rows
            ])),
            "sample_count": len(sample_ids),
            "audit_ids_hash": ids["sample_ids_hash"],
        })
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    p0 = {
        row["target_modality"]: row["recovery_loss"]
        for row in rows if row["state"] == "pretrain_final"
    }
    for row in rows:
        row["variance_ratio"] = (
            row["prediction_variance"]
            / max(abs(row["target_variance"]), 1e-12)
        )
        baseline = p0[row["target_modality"]]
        row["recovery_ratio_to_p0"] = (
            row["recovery_loss"] / max(abs(baseline), 1e-12)
        )
        row["forget_percent"] = (
            (row["recovery_loss"] - baseline)
            / max(abs(baseline), 1e-12) * 100.0
        )
    _write_csv(output / "recovery_retention.csv", rows)
    result = {
        "task": task,
        "seed": int(seed),
        "audit_ids": str(audit_ids),
        "fixed_decoder_and_targets": True,
        "rows": rows,
    }
    (output / "recovery_retention.json").write_text(
        json.dumps(result, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    log_func(
        "CMSR retention {}: best={:+.2f}% final={:+.2f}%".format(
            task,
            next(row["forget_percent"] for row in rows if (
                row["state"] == "supervised_best"
                and row["target_modality"] == "overall"
            )),
            next(row["forget_percent"] for row in rows if (
                row["state"] == "supervised_final"
                and row["target_modality"] == "overall"
            )),
        )
    )
    return result


def parameter_role(name):
    """Return the diagnostic role and module group for one system parameter."""
    if name.startswith("target_embeddings."):
        return "frozen_target", "frozen_target_embedding"
    if name.startswith("recovery_heads."):
        return "recovery_only", "recovery_decoder"
    if name.startswith("mask_tokens."):
        return "recovery_only", "mask_token"
    if name.startswith("pamfn.fc."):
        return "score_only", "score_head"
    if name.startswith(("pamfn.model_r.", "pamfn.model_f.")):
        return "frozen_backbone", (
            "rgb_branch" if name.startswith("pamfn.model_r.")
            else "flow_branch"
        )
    if not name.startswith("pamfn."):
        return "excluded", "other"
    if ".embedding." in name:
        return "shared", "embedding"
    if name.startswith("pamfn.model_a."):
        return "shared", "audio_trainable_part"
    if ".s_fusion." in name:
        return "shared", "MSFD"
    if ".f_fusion.proj1." in name or ".f_fusion.ffn." in name:
        return "shared", "AFM"
    if ".f_fusion." in name or name == "pamfn.tau":
        return "shared", "CMFD"
    if ".conv." in name or ".short_cut." in name:
        return "shared", "mixed_branch"
    return "shared", "mixed_branch"


def _parameter_rows(system, task):
    rows = []
    for name, parameter in system.named_parameters():
        role, group = parameter_role(name)
        rows.append({
            "task": task,
            "parameter": name,
            "role": role,
            "module_group": group,
            "requires_grad": bool(parameter.requires_grad),
            "numel": int(parameter.numel()),
        })
    return rows


def _save_buffers(module):
    return {
        name: value.detach().clone()
        for name, value in module.named_buffers()
    }


def _restore_buffers(module, state):
    with torch.no_grad():
        for name, value in module.named_buffers():
            value.copy_(state[name])


def _gradient_stats(score_grads, recovery_grads, names, groups):
    totals = {}
    per_parameter = []
    for score, recovery, name, group in zip(
            score_grads, recovery_grads, names, groups):
        score_value = (
            torch.zeros_like(recovery) if score is None else score
        ) if recovery is not None else score
        recovery_value = (
            torch.zeros_like(score) if recovery is None else recovery
        ) if score is not None else recovery
        if score_value is None and recovery_value is None:
            dot = score_sq = recovery_sq = 0.0
        else:
            dot = float(torch.sum(score_value * recovery_value).item())
            score_sq = float(torch.sum(score_value ** 2).item())
            recovery_sq = float(torch.sum(recovery_value ** 2).item())
        bucket = totals.setdefault(
            group, {"dot": 0.0, "score_sq": 0.0, "recovery_sq": 0.0}
        )
        bucket["dot"] += dot
        bucket["score_sq"] += score_sq
        bucket["recovery_sq"] += recovery_sq
        per_parameter.append({
            "parameter": name,
            "module_group": group,
            "dot": dot,
            "score_norm": math.sqrt(score_sq),
            "recovery_norm": math.sqrt(recovery_sq),
            "score_gradient_missing": score is None,
            "recovery_gradient_missing": recovery is None,
        })
    global_values = {"dot": 0.0, "score_sq": 0.0, "recovery_sq": 0.0}
    rows = []
    for group, values in totals.items():
        denominator = math.sqrt(
            values["score_sq"] * values["recovery_sq"]
        )
        cosine = values["dot"] / denominator if denominator > 0 else 0.0
        rows.append({
            "module_group": group,
            "dot": values["dot"],
            "score_norm": math.sqrt(values["score_sq"]),
            "recovery_norm": math.sqrt(values["recovery_sq"]),
            "norm_ratio": (
                math.sqrt(values["recovery_sq"])
                / max(math.sqrt(values["score_sq"]), 1e-12)
            ),
            "cosine": cosine,
            "conflict": cosine < 0,
        })
        for key in global_values:
            global_values[key] += values[key]
    denominator = math.sqrt(
        global_values["score_sq"] * global_values["recovery_sq"]
    )
    cosine = (
        global_values["dot"] / denominator if denominator > 0 else 0.0
    )
    global_row = {
        "module_group": "overall",
        "dot": global_values["dot"],
        "score_norm": math.sqrt(global_values["score_sq"]),
        "recovery_norm": math.sqrt(global_values["recovery_sq"]),
        "norm_ratio": (
            math.sqrt(global_values["recovery_sq"])
            / max(math.sqrt(global_values["score_sq"]), 1e-12)
        ),
        "cosine": cosine,
        "conflict": cosine < 0,
    }
    return global_row, rows, per_parameter


def _fixed_batches(dataset_config, seed, count):
    dataset = _audit_dataset(dataset_config, None, seed)
    produced = 0
    epoch = 0
    while produced < count:
        dataset.set_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_size=dataset_config["batch_size"],
            shuffle=False,
            pin_memory=False,
            num_workers=0,
        )
        for batch in loader:
            yield produced, epoch, batch
            produced += 1
            if produced >= count:
                return
        epoch += 1


def go_cmsr_gradient_conflict(
        model_config, dataset_config, output_dir, pretrain_checkpoint,
        supervised_best_checkpoint, supervised_final_checkpoint,
        seed=0, batch_count=20, log_func=None):
    """Compare score and recovery gradients on identical fixed batches."""
    if batch_count != 20:
        raise ValueError("CMSR transfer diagnosis requires exactly 20 batches")
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    task = dataset_config["dataset_name"]
    pretrain = _load_and_validate_pretrain(
        pretrain_checkpoint, task, seed, "cmsr"
    )
    state_dicts = {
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
    parameter_audit = []
    trace_hashes = {}
    for state_name in TRANSFER_STATES:
        system = _system_at_state(
            model_config, pretrain, state_dicts[state_name]
        ).to(device)
        system.train()
        named_shared = [
            (name, value, parameter_role(name)[1])
            for name, value in system.named_parameters()
            if value.requires_grad and parameter_role(name)[0] == "shared"
        ]
        if not named_shared:
            raise RuntimeError("CMSR_TRANSFER_SHARED_PARAMETERS_EMPTY")
        names = [value[0] for value in named_shared]
        parameters = [value[1] for value in named_shared]
        groups = [value[2] for value in named_shared]
        if state_name == "pretrain_final":
            parameter_audit = _parameter_rows(system, task)
        trace_digest = hashlib.sha256()
        for batch_index, diagnostic_epoch, batch in _fixed_batches(
                dataset_config, seed, batch_count):
            inputs, valid_mask, sample_ids, metadata = _prepare_pretrain_batch(
                batch, device
            )
            labels = batch[3].float().to(device).reshape(-1)
            target_modality = MODALITIES[batch_index % len(MODALITIES)]
            frozen_buffers = _save_buffers(system)
            rng_seed = stable_seed(
                "cmsr_gradient", task, seed, batch_index
            )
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
                    inputs, valid_mask, sample_ids,
                    task, seed, diagnostic_epoch, batch_index,
                    target_modality=target_modality,
                )
            recovery_grads = torch.autograd.grad(
                recovery["loss"], parameters, allow_unused=True
            )
            _restore_buffers(system, frozen_buffers)
            overall, modules, _ = _gradient_stats(
                score_grads, recovery_grads, names, groups
            )
            base = {
                "task": task,
                "seed": int(seed),
                "state": state_name,
                "batch_index": int(batch_index),
                "diagnostic_epoch": int(diagnostic_epoch),
                "target_modality": target_modality,
                "sample_count": len(sample_ids),
                "score_loss": float(score_loss.item()),
                "recovery_loss": float(recovery["loss"].item()),
            }
            batch_rows.append({**base, **overall})
            module_rows.extend({**base, **row} for row in modules)
            trace_payload = {
                "batch_index": batch_index,
                "diagnostic_epoch": diagnostic_epoch,
                "sample_ids": sample_ids,
                "crop_starts": metadata["crop_start"].tolist(),
                "target_modality": target_modality,
                "mask_trace": recovery["mask_trace"],
            }
            trace_digest.update(json.dumps(
                trace_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8"))
        trace_hashes[state_name] = trace_digest.hexdigest()
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(set(trace_hashes.values())) != 1:
        raise RuntimeError("CMSR_TRANSFER_FIXED_BATCH_TRACE_MISMATCH")
    _write_csv(output / "gradient_conflict_batches.csv", batch_rows)
    _write_csv(output / "gradient_conflict_modules.csv", module_rows)
    _write_csv(output / "trainable_parameter_audit.csv", parameter_audit)
    summaries = []
    for state_name in TRANSFER_STATES:
        selected = [
            row for row in batch_rows if row["state"] == state_name
        ]
        summaries.append({
            "task": task,
            "seed": int(seed),
            "state": state_name,
            "mean_cosine": float(np.mean([
                row["cosine"] for row in selected
            ])),
            "median_cosine": float(np.median([
                row["cosine"] for row in selected
            ])),
            "conflict_rate": float(np.mean([
                row["conflict"] for row in selected
            ])),
            "batch_count": len(selected),
            "batch_trace_hash": trace_hashes[state_name],
        })
    _write_csv(output / "gradient_conflict_summary.csv", summaries)
    result = {
        "task": task,
        "seed": int(seed),
        "fixed_batch_count": int(batch_count),
        "trace_hash": next(iter(trace_hashes.values())),
        "summaries": summaries,
    }
    (output / "gradient_conflict.json").write_text(
        json.dumps(result, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    final = next(
        row for row in summaries if row["state"] == "supervised_final"
    )
    log_func(
        "CMSR gradient conflict {}: cosine={:+.4f} rate={:.1f}%".format(
            task, final["mean_cosine"], final["conflict_rate"] * 100
        )
    )
    return result
