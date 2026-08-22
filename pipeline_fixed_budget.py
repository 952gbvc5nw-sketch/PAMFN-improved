"""Method-independent fixed-budget posthoc diagnostic for RG rubric factors.

This module intentionally reuses the audited VSFT full-train machinery.  It
does not select a budget, inspect validation metrics, or alter model/loss
configuration.  The only protocol change is replacing the VSFT-selected step
count with the original PAMFN epoch budget from ``configs/RG_feats2.py``.
"""

import copy
import inspect
import json
import math
import os
import random

import torch

from datasets import read_labels
from main import load_config
from pipeline import _format_loss_components, setup_seed
from pipeline_clean import (
    TestAccessGuard,
    _git_commit,
    _json_ready_evaluation,
    _modality_checkpoint_hashes,
    _write_json,
    _write_predictions,
    build_clean_test_loader,
    evaluate,
    load_checkpoint,
    save_checkpoint,
)
from pipeline_vsft import (
    _build_initialized_model,
    _full_train_ids,
    _parameter_counts,
    _phase_checkpoint_payload,
    _train_limited_epoch,
    build_full_train_loader,
    optimizer_step_budget,
)
from utils.reproducibility import (
    canonical_hash,
    enable_deterministic_training,
    stable_seed,
    state_dict_sha256,
)


DIAGNOSTIC_LABEL = "FIXED_BUDGET_POSTHOC_DIAGNOSTIC"
RG_ACTIONS = ("Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "factor_aux")


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _source_line(path, task):
    lines = open(path, "r", encoding="utf-8").read().splitlines()
    candidates = [
        index for index, line in enumerate(lines, 1)
        if '"epoch"' in line and ('"{}"'.format(task)) in line
    ]
    return candidates[0] if candidates else 0


def original_budget_record(task, feats=2):
    """Read the budget from the original PAMFN multimodal configuration."""
    if task not in RG_ACTIONS:
        raise ValueError("fixed rubric budget is restricted to RG actions")
    config = load_config(task, feats)
    current = config.multi_modality
    epochs = int(current["epoch"][task])
    batch_size = int(current["batch_size"])
    sample_count = len(read_labels(task, True))
    budget, steps_per_epoch = optimizer_step_budget(
        epochs, sample_count, batch_size
    )
    source = os.path.abspath(inspect.getsourcefile(config))
    return {
        "action": task,
        "original_full_epochs": epochs,
        "official_train_samples": sample_count,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "fixed_optimizer_budget": budget,
        "config_source_file": source,
        "config_source_line": _source_line(source, task),
    }


def _split_from_checkpoint(payload):
    ids = payload.get("split_ids", {})
    required = ("train_ids", "validation_ids", "test_ids")
    if any(name not in ids for name in required):
        raise ValueError("formal checkpoint is missing split IDs")
    return {
        "task": payload["task"],
        "train_ids": list(ids["train_ids"]),
        "validation_ids": list(ids["validation_ids"]),
        "test_ids": list(ids["test_ids"]),
        "thresholds": list(payload.get("thresholds", ())),
    }


def frozen_training_config(full_config):
    """Return all method settings that fixed-budget training must preserve."""
    arguments = full_config.get("arguments", {})
    argument_keys = (
        "action", "feats", "multi_modality", "seed", "feat_dir",
        "sequence_sampling", "quality_aux_mode", "rubric_mode",
        "rubric_manifest", "shared_rank_weight", "shared_list_weight",
        "ordinal_grade_weight", "ordinal_coral_weight",
        "ordinal_prototype_weight",
    )
    return {
        "arguments": {
            key: arguments.get(key) for key in argument_keys
        },
        "dataset_config": copy.deepcopy(full_config.get("dataset_config")),
        "model_config": copy.deepcopy(
            full_config.get("fulltrain_model_config")
        ),
        "optimizer_config": copy.deepcopy(
            full_config.get("optimizer_config")
        ),
        "scheduler_config": copy.deepcopy(
            full_config.get("scheduler_config")
        ),
    }


def validate_formal_checkpoint(payload, task, method, budget_record):
    """Fail closed when the frozen formal configuration is inconsistent."""
    mismatches = []
    if payload.get("task") != task:
        mismatches.append("task")
    if int(payload.get("seed", -1)) != 0:
        mismatches.append("seed")
    if payload.get("phase") != "fulltrain":
        mismatches.append("phase")
    full = payload.get("config")
    if not isinstance(full, dict):
        mismatches.append("config")
        full = {}
    dataset = full.get("dataset_config") or {}
    model = (full.get("fulltrain_model_config") or {}).get(
        "model_conf", {}
    )
    optimizer = full.get("optimizer_config") or {}
    scheduler = full.get("scheduler_config") or {}
    arguments = full.get("arguments") or {}
    expected_mode = "none" if method == "base" else "factor_aux"
    expected = {
        "arguments.action": (arguments.get("action"), task),
        "arguments.seed": (int(arguments.get("seed", -1)), 0),
        "arguments.rubric_mode": (
            arguments.get("rubric_mode"), expected_mode
        ),
        "dataset.dataset_name": (dataset.get("dataset_name"), task),
        "dataset.batch_size": (
            int(dataset.get("batch_size", -1)),
            budget_record["batch_size"],
        ),
        "dataset.return_rubric_labels": (
            bool(dataset.get("return_rubric_labels")),
            method == "factor_aux",
        ),
        "model.dataset_name": (model.get("dataset_name"), task),
        "model.rubric_mode": (model.get("rubric_mode"), expected_mode),
        "scheduler.epoch_num": (
            int(scheduler.get("epoch_num", -1)),
            budget_record["original_full_epochs"],
        ),
    }
    if method == "factor_aux":
        expected.update({
            "model.factor_names": (
                tuple(model.get("rubric_factor_names", ())),
                ("difficulty", "execution", "penalty"),
            ),
            "model.lambda_factor": (
                float(model.get("rubric_factor_weight", -1)), 0.1
            ),
            "model.normalization": (
                bool(model.get("rubric_normalization_stats")), True
            ),
        })
    for name, (actual, wanted) in expected.items():
        if actual != wanted:
            mismatches.append(name)
    for name in ("optim", "lr", "weight_decay", "reduce_fc_lr"):
        if name not in optimizer:
            mismatches.append("optimizer." + name)
    for name in ("scheduler", "epoch_num", "scheduler_steps"):
        if name not in scheduler:
            mismatches.append("scheduler." + name)
    return {
        "passed": not mismatches,
        "mismatches": sorted(set(mismatches)),
        "formal_rubric_config_hash": canonical_hash(
            frozen_training_config(full)
        ),
        "frozen_config": frozen_training_config(full),
    }


def go_fixed_budget(
        formal_checkpoint, output_dir, task, method, seed=0,
        split_seed=0, max_steps=None, clip_grad=False, log_func=None):
    """Train from scratch for the original fixed budget and test once."""
    if task not in RG_ACTIONS or method not in METHODS:
        raise ValueError("unsupported fixed-budget task/method")
    log_func = log_func or print
    os.makedirs(output_dir, exist_ok=True)
    budget = original_budget_record(task)
    payload = _torch_load(formal_checkpoint)
    verification = validate_formal_checkpoint(
        payload, task, method, budget
    )
    if not verification["passed"]:
        _write_json(
            os.path.join(output_dir, "config_verification.json"),
            verification,
        )
        raise RuntimeError(
            "CONFIG_MISMATCH: " + ", ".join(verification["mismatches"])
        )
    full_config = payload["config"]
    model_config = copy.deepcopy(full_config["fulltrain_model_config"])
    optimizer_config = copy.deepcopy(full_config["optimizer_config"])
    scheduler_config = copy.deepcopy(full_config["scheduler_config"])
    dataset_config = copy.deepcopy(full_config["dataset_config"])
    split = _split_from_checkpoint(payload)
    del payload

    fixed_training_config = frozen_training_config(full_config)
    verification["fixed_budget_config_hash"] = canonical_hash(
        fixed_training_config
    )
    verification["hashes_match"] = (
        verification["formal_rubric_config_hash"]
        == verification["fixed_budget_config_hash"]
    )
    verification["only_protocol_change"] = (
        "VSFT validation-selected optimizer steps -> original PAMFN fixed "
        "optimizer-step budget"
    )
    verification.pop("frozen_config", None)
    _write_json(
        os.path.join(output_dir, "config_verification.json"), verification
    )
    if not verification["hashes_match"]:
        raise RuntimeError("CONFIG_MISMATCH: frozen config hashes differ")

    deterministic_settings = enable_deterministic_training()
    setup_seed(seed)
    random.seed(seed)
    total_budget = int(budget["fixed_optimizer_budget"])
    requested_budget = total_budget
    if max_steps is not None:
        if int(max_steps) < 1:
            raise ValueError("max_steps must be positive")
        requested_budget = min(int(max_steps), total_budget)
    run_kind = "smoke" if requested_budget != total_budget else "formal"

    model, optimizer, scheduler, initialization_seed, pamfn_hash, \
        score_hash, full_initial_hash = _build_initialized_model(
            task, seed, model_config, optimizer_config, scheduler_config
        )
    modality_hashes = _modality_checkpoint_hashes(model_config)
    formal_trace_path = os.path.join(
        os.path.dirname(os.path.abspath(formal_checkpoint)),
        "fairness_trace.json",
    )
    formal_result_path = os.path.join(
        os.path.dirname(os.path.abspath(formal_checkpoint)),
        "vsft_result.json",
    )
    if not os.path.isfile(formal_trace_path) or not os.path.isfile(
            formal_result_path):
        raise RuntimeError(
            "CONFIG_MISMATCH: formal fairness_trace.json or "
            "vsft_result.json is missing"
        )
    with open(formal_trace_path, "r", encoding="utf-8") as handle:
        formal_trace = json.load(handle)
    with open(formal_result_path, "r", encoding="utf-8") as handle:
        formal_result = json.load(handle)
    trace_checks = {
        "formal_result_complete": formal_result.get("status") == "complete",
        "formal_result_method": formal_result.get("method") == method,
        "formal_result_task": formal_result.get("task") == task,
        "optimizer_config_hash": formal_trace.get(
            "optimizer_config_hash"
        ) == canonical_hash(optimizer_config),
        "scheduler_config_hash": formal_trace.get(
            "scheduler_config_hash"
        ) == canonical_hash(scheduler_config),
        "modality_checkpoint_hashes": formal_trace.get(
            "modality_checkpoint_hashes"
        ) == modality_hashes,
        "initial_pamfn_state_hash": formal_trace.get(
            "initial_pamfn_state_hash"
        ) == pamfn_hash,
        "initial_score_head_hash": formal_trace.get(
            "initial_score_head_hash"
        ) == score_hash,
    }
    verification["formal_trace_checks"] = trace_checks
    verification["passed"] = bool(
        verification["passed"] and all(trace_checks.values())
    )
    if not verification["passed"]:
        verification["mismatches"] = verification.get(
            "mismatches", []
        ) + [
            "formal_trace." + name
            for name, passed in trace_checks.items() if not passed
        ]
        _write_json(
            os.path.join(output_dir, "config_verification.json"),
            verification,
        )
        raise RuntimeError(
            "CONFIG_MISMATCH: " + ", ".join(verification["mismatches"])
        )
    _write_json(
        os.path.join(output_dir, "config_verification.json"), verification
    )
    loader, full_ids, sampler_seed, crop_seed = build_full_train_loader(
        dataset_config, split, seed, split_seed
    )
    official_ids = _full_train_ids(split)
    if full_ids != official_ids:
        raise AssertionError("official full-train order changed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    parameter_count, auxiliary_count = _parameter_counts(model)
    steps = 0
    epoch = 0
    sample_hashes = []
    crop_hashes = []
    history = []
    warnings = []
    log_func(
        "{}: action={} method={} budget={}/{}".format(
            DIAGNOSTIC_LABEL, task, method, requested_budget, total_budget
        )
    )
    while steps < requested_budget:
        result = _train_limited_epoch(
            model, optimizer, scheduler, loader, epoch,
            requested_budget - steps, clip_grad=clip_grad,
        )
        if result["optimizer_steps"] < 1:
            raise RuntimeError("fixed-budget training made no update")
        steps += int(result["optimizer_steps"])
        sample_hashes.append(result["sample_order_hash"])
        crop_hashes.append(result["crop_trace_hash"])
        components = result["components"]
        ratio = float(components.get("rubric_loss_scale_ratio", 0.0))
        warning = ratio > 1.0
        if warning:
            warnings.append(epoch)
        record = {
            "task": task,
            "method": method,
            "epoch": int(epoch),
            "cumulative_optimizer_steps": int(steps),
            "train_mse": float(result["mse"]),
            "train_objective": float(result["objective"]),
            "rubric_factor_loss": float(
                components.get("rubric_factor_loss", 0.0)
            ),
            "weighted_rubric_factor": float(
                components.get("weighted_rubric_factor", 0.0)
            ),
            "rubric_loss_scale_ratio": ratio,
            "loss_scale_warning": bool(warning),
        }
        history.append(record)
        log_func(
            "FixedBudget[{}] Steps {}/{} TrainMSE {:.6f} {}{}".format(
                epoch, steps, requested_budget, result["mse"],
                _format_loss_components(components),
                " LOSS_SCALE_WARNING" if warning else "",
            )
        )
        epoch += 1
    if steps != requested_budget:
        raise AssertionError("fixed optimizer budget mismatch")

    history_path = os.path.join(output_dir, "loss_scale_history.jsonl")
    with open(history_path, "w", encoding="utf-8") as handle:
        for record in history:
            handle.write(json.dumps(record) + "\n")

    checkpoint_path = os.path.join(output_dir, "fixed_budget_final.pt")
    checkpoint = _phase_checkpoint_payload(
        model, optimizer, scheduler, task, seed, split_seed,
        "fixed_budget", steps, epoch - 1, split, full_config,
        thresholds=model_config["model_conf"].get(
            "ordinal_quality_thresholds", ()
        ),
        extra={
            "diagnostic_label": DIAGNOSTIC_LABEL,
            "run_kind": run_kind,
            "fixed_optimizer_budget": requested_budget,
            "original_full_optimizer_budget": total_budget,
            "official_train_ids": full_ids,
            "formal_rubric_config_hash": verification[
                "formal_rubric_config_hash"
            ],
            "fixed_budget_config_hash": verification[
                "fixed_budget_config_hash"
            ],
        },
    )
    save_checkpoint(checkpoint_path, checkpoint)
    checkpoint_hash = state_dict_sha256(checkpoint["state_dict"])
    load_checkpoint(
        checkpoint_path, model, expected_task=task, expected_seed=seed
    )
    reload_hash = state_dict_sha256(model.state_dict())
    if checkpoint_hash != reload_hash:
        raise AssertionError("fixed checkpoint reload changed parameters")

    test_guard = TestAccessGuard()
    test_guard.mark_training_complete()
    test_loader = build_clean_test_loader(
        dataset_config, split, guard=test_guard
    )
    test_seed = stable_seed(task, seed, split_seed, "test")
    test = evaluate(model, test_loader, eval_seed=test_seed)
    test_metrics = _json_ready_evaluation(test)
    test_metrics.update({
        "checkpoint": "fixed_budget_final.pt",
        "test_evaluations": 1,
    })
    _write_predictions(
        os.path.join(output_dir, "final_test_predictions.csv"),
        split["test_ids"], test,
    )
    _write_json(
        os.path.join(output_dir, "final_test_metrics.json"), test_metrics
    )

    integrity = {
        "diagnostic_label": DIAGNOSTIC_LABEL,
        "task": task,
        "method": method,
        "run_kind": run_kind,
        "validation_evaluations": 0,
        "test_evaluations_during_training": 0,
        "test_evaluations_after_reload": 1,
        "optimizer_step_budget_exact": steps == requested_budget,
        "requested_optimizer_steps": requested_budget,
        "actual_optimizer_steps": steps,
        "official_full_train_ids": set(full_ids) == set(official_ids),
        "official_test_excluded": not bool(
            set(split["test_ids"]) & set(full_ids)
        ),
        "checkpoint_reload_exact": checkpoint_hash == reload_hash,
        "formal_config_hash_match": verification["hashes_match"],
        "git_commit_available": _git_commit() != "unavailable",
    }
    trace = {
        "task": task,
        "method": method,
        "seed": int(seed),
        "split_seed": int(split_seed),
        "official_full_train_ids_hash": canonical_hash(full_ids),
        "fulltrain_sample_order_hash": canonical_hash(sample_hashes),
        "fulltrain_crop_trace_hash": canonical_hash(crop_hashes),
        "sampler_seed": sampler_seed,
        "crop_seed": crop_seed,
        "initialization_seed": initialization_seed,
        "factor_auxiliary_seed": (
            initialization_seed if method == "factor_aux" else None
        ),
        "factor_auxiliary_initialization_policy": (
            "frozen deterministic model-construction stream after PAMFN; "
            "common PAMFN and score-head hashes are checked"
            if method == "factor_aux" else "not_applicable"
        ),
        "initial_pamfn_state_hash": pamfn_hash,
        "initial_score_head_hash": score_hash,
        "initial_full_state_hash": full_initial_hash,
        "modality_checkpoint_hashes": modality_hashes,
        "optimizer_config_hash": canonical_hash(optimizer_config),
        "scheduler_config_hash": canonical_hash(scheduler_config),
        "formal_rubric_config_hash": verification[
            "formal_rubric_config_hash"
        ],
        "fixed_budget_config_hash": verification[
            "fixed_budget_config_hash"
        ],
        "deterministic_settings": deterministic_settings,
    }
    _write_json(os.path.join(output_dir, "protocol_integrity.json"), integrity)
    _write_json(os.path.join(output_dir, "fairness_trace.json"), trace)
    result = {
        "status": "complete",
        "diagnostic_label": DIAGNOSTIC_LABEL,
        "task": task,
        "method": method,
        "seed": int(seed),
        "run_kind": run_kind,
        "budget": budget,
        "actual_optimizer_steps": steps,
        "final_test": test_metrics,
        "parameter_count": parameter_count,
        "auxiliary_parameter_count": auxiliary_count,
        "loss_scale_warning_count": len(warnings),
        "protocol_integrity": integrity,
    }
    _write_json(os.path.join(output_dir, "fixed_budget_result.json"), result)
    log_func(
        "Fixed-budget final: task={} method={} test_coef={:.2f} "
        "test_mse={:.6f}".format(
            task, method, test["srcc"] * 100, test["mse"]
        )
    )
    return result
