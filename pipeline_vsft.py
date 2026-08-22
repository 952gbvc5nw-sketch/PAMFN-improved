"""Validation-selected optimizer budget followed by full-train retraining."""

import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from datasets import AQADataset, read_labels
from pipeline import (
    _format_loss_components,
    _prepare_batch,
    _spearman,
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
)
from pipeline_clean import (
    EpochDeterministicSampler,
    TestAccessGuard,
    _git_commit,
    _json_ready_evaluation,
    _modality_checkpoint_hashes,
    _pamfn_parameter,
    _score_head_parameter,
    _worker_init,
    _write_json,
    _write_predictions,
    build_clean_test_loader,
    clean_selection_key,
    evaluate,
    load_checkpoint,
    save_checkpoint,
)
from utils.reproducibility import (
    canonical_hash,
    enable_deterministic_training,
    rng_state,
    stable_seed,
    state_dict_sha256,
)


VSFT_SELECTION_PROTOCOL = "collapse_guarded_srcc"


class VSFTPhaseGuard:
    """Make forbidden validation/test access explicit and testable."""

    def __init__(self):
        self.phase = "development"
        self.test_evaluations = 0

    def require_validation(self):
        if self.phase != "development":
            raise RuntimeError("validation selection is forbidden in full-train phase")

    def require_test(self):
        if self.phase != "test":
            raise RuntimeError("test access before full-train completion")
        if self.test_evaluations >= 1:
            raise RuntimeError("VSFT test may only be evaluated once")
        self.test_evaluations += 1

    def start_fulltrain(self):
        self.phase = "fulltrain"

    def start_test(self):
        if self.phase != "fulltrain":
            raise RuntimeError("VSFT test requires completed full-train phase")
        self.phase = "test"


def optimizer_step_budget(original_epochs, sample_count, batch_size):
    if original_epochs < 1 or sample_count < 1 or batch_size < 1:
        raise ValueError("epochs, sample_count, and batch_size must be positive")
    steps_per_epoch = int(math.ceil(sample_count / float(batch_size)))
    return int(original_epochs) * steps_per_epoch, steps_per_epoch


def _full_train_ids(split):
    official_ids = [sample_id for sample_id, _ in read_labels(split["task"], True)]
    development_ids = set(split["train_ids"])
    validation_ids = set(split["validation_ids"])
    if development_ids & validation_ids:
        raise ValueError("development train and validation IDs overlap")
    if set(official_ids) != development_ids | validation_ids:
        raise ValueError("Clean split does not reconstruct the official train set")
    if set(official_ids) & set(split["test_ids"]):
        raise ValueError("official train and test IDs overlap")
    return official_ids


def build_full_train_loader(dataset_kwargs, split, seed=0, split_seed=0):
    common = dict(dataset_kwargs)
    batch_size = int(common.pop("batch_size", 32))
    num_workers = int(common.pop("num_workers", 2))
    task = split["task"]
    full_ids = _full_train_ids(split)
    sampler_seed = stable_seed(task, seed, split_seed, "vsft_fulltrain_loader")
    crop_seed = stable_seed(task, seed, split_seed, "vsft_fulltrain_crop")
    dataset = AQADataset(
        **common, is_train=True, label_split="train",
        sample_ids=full_ids, sequence_sampling="legacy",
        squeeze_rgb_feat="mean", deterministic_crop_seed=crop_seed,
        training_seed=seed, split_seed=split_seed,
    )
    dataset.dataset_name = task
    sampler = EpochDeterministicSampler(dataset, sampler_seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, pin_memory=False,
        num_workers=num_workers, sampler=sampler, worker_init_fn=_worker_init,
    )
    return loader, full_ids, sampler_seed, crop_seed


def _set_loader_epoch(loader, epoch):
    set_epoch = getattr(loader.dataset, "set_epoch", None)
    if set_epoch is not None:
        set_epoch(epoch)
    sampler_set_epoch = getattr(loader.sampler, "set_epoch", None)
    if sampler_set_epoch is not None:
        sampler_set_epoch(epoch)


def _train_limited_epoch(
        model, optimizer, scheduler, loader, epoch, remaining_steps,
        clip_grad=False):
    if remaining_steps < 1:
        raise ValueError("remaining_steps must be positive")
    model.train()
    _set_loader_epoch(loader, epoch)
    device = next(model.parameters()).device
    predictions = []
    labels = []
    component_sums = {}
    objective_sum = 0.0
    mse_sum = 0.0
    sample_count = 0
    sample_order = []
    crop_trace = []
    steps = 0
    started = time.time()
    for batch in loader:
        if steps >= remaining_steps:
            break
        model_input, label, metadata, rubric_labels = _prepare_batch(
            batch, device, return_metadata=True, return_rubric=True
        )
        ids = [str(value) for value in metadata]
        sample_order.extend(ids)
        crop_trace.extend([
            list(loader.dataset.crop_trace_entry(sample_id))
            for sample_id in ids
        ])
        prediction, other_info = model(model_input)
        component_fn = getattr(model, "call_training_loss_components", None)
        if component_fn is None:
            objective = model.call_loss(prediction, label)
            components = {}
        else:
            if rubric_labels is not None:
                other_info["rubric_labels"] = rubric_labels
            components = component_fn(prediction, label, **other_info)
            objective = components["objective"]
        mse = torch.mean(
            (prediction.reshape(-1) - label.reshape(-1)) ** 2
        )
        optimizer.zero_grad()
        objective.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        count = int(label.shape[0])
        objective_sum += float(objective.detach().item()) * count
        mse_sum += float(mse.detach().item()) * count
        sample_count += count
        for name, value in components.items():
            if name != "objective":
                component_sums[name] = component_sums.get(name, 0.0) + (
                    float(value.detach().item()) * count
                )
        predictions.extend(prediction.detach().cpu().reshape(-1).tolist())
        labels.extend(label.detach().cpu().reshape(-1).tolist())
        steps += 1
    if scheduler is not None:
        scheduler.step(epoch + 1)
    return {
        "optimizer_steps": steps,
        "mse": mse_sum / max(sample_count, 1),
        "objective": objective_sum / max(sample_count, 1),
        "coef": _spearman(predictions, labels),
        "components": {
            name: value / max(sample_count, 1)
            for name, value in component_sums.items()
        },
        "sample_order_hash": canonical_hash(sample_order),
        "crop_trace_hash": canonical_hash(crop_trace),
        "time": time.time() - started,
    }


def _build_initialized_model(
        task, seed, model_config, optimizer_config, scheduler_config):
    initialization_seed = stable_seed(task, seed, "pamfn_initialization")
    setup_seed(initialization_seed)
    model = build_model(**model_config)
    state = model.state_dict()
    initial_pamfn_hash = state_dict_sha256(state, _pamfn_parameter)
    initial_score_head_hash = state_dict_sha256(state, _score_head_parameter)
    initial_full_hash = state_dict_sha256(state)
    setup_seed(stable_seed(task, seed, "training_stream"))
    optimizer = build_optimizer(
        model, model_name=model_config["model_name"], **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    return (
        model, optimizer, scheduler, initialization_seed,
        initial_pamfn_hash, initial_score_head_hash, initial_full_hash,
    )


def _parameter_counts(model):
    total = sum(value.numel() for value in model.parameters())
    pamfn = sum(
        value.numel() for name, value in model.named_parameters()
        if _pamfn_parameter(name)
    )
    return total, total - pamfn


def _phase_checkpoint_payload(
        model, optimizer, scheduler, task, seed, split_seed, phase,
        optimizer_steps, epoch, split, full_config, thresholds=None,
        extra=None):
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "task": task,
        "seed": int(seed),
        "split_seed": int(split_seed),
        "phase": phase,
        "epoch": int(epoch),
        "optimizer_steps": int(optimizer_steps),
        "split_ids": {
            "train_ids": split["train_ids"],
            "validation_ids": split["validation_ids"],
            "test_ids": split["test_ids"],
        },
        "thresholds": list(
            split["thresholds"] if thresholds is None else thresholds
        ),
        "rng_states": rng_state(),
        "git_commit": _git_commit(),
        "config": full_config,
    }
    if getattr(model, "rubric_mode", "none") != "none":
        payload.update({
            "rubric_mode": model.rubric_mode,
            "factor_names": list(model.rubric_factor_names),
            "factor_normalization_stats": (
                model.rubric_auxiliary.normalization_stats()
            ),
            "rule_available": bool(model.rubric_rule_available),
            "verified_rule": model.rubric_verified_rule,
            "lambda_factor": float(model.rubric_factor_weight),
            "lambda_rule": float(model.rubric_rule_weight),
            "label_schema_hash": model.rubric_label_schema_hash,
            "dataset_label_file_hash": dict(
                model.rubric_dataset_label_file_hash
            ),
        })
    if extra:
        payload.update(extra)
    return payload


def _write_history_record(handle, record):
    handle.write(json.dumps(record) + "\n")
    handle.flush()


def go_vsft(
        development_model_config, fulltrain_model_config,
        optimizer_config, scheduler_config, dataset_config,
        original_epochs, split, output_dir, seed=0, split_seed=0,
        clip_grad=False, full_config=None, log_func=None,
        method="base", require_git_commit=False):
    """Select a step budget on validation, retrain full data, test once."""
    log_func = log_func or print
    git_commit = _git_commit()
    if require_git_commit and git_commit == "unavailable":
        raise RuntimeError(
            "formal VSFT requires an available git commit"
        )
    deterministic_settings = enable_deterministic_training()
    setup_seed(seed)
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    task = split["task"]
    guard = VSFTPhaseGuard()
    test_guard = TestAccessGuard()

    # Phase A uses only the already-audited Clean development split.
    from pipeline_clean import build_clean_train_validation_loaders
    dev_loader, validation_loader, dev_sampler_seed, dev_crop_seed = (
        build_clean_train_validation_loaders(
            dataset_config, split, seed, split_seed
        )
    )
    batch_size = int(dataset_config.get("batch_size", 32))
    official_train_ids = _full_train_ids(split)
    max_full_steps, steps_per_full_epoch = optimizer_step_budget(
        original_epochs, len(official_train_ids), batch_size
    )
    dev_steps_per_epoch = len(dev_loader)
    validation_seed = stable_seed(task, seed, split_seed, "validation")
    test_seed = stable_seed(task, seed, split_seed, "test")

    (
        dev_model, dev_optimizer, dev_scheduler, initialization_seed,
        dev_initial_pamfn_hash, dev_initial_score_head_hash,
        dev_initial_full_hash,
    ) = _build_initialized_model(
        task, seed, development_model_config,
        optimizer_config, scheduler_config,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_model.to(device)
    total_parameters, auxiliary_parameters = _parameter_counts(dev_model)
    best_key = None
    selected_record = None
    selected_path = os.path.join(output_dir, "development_selected.pt")
    history_path = os.path.join(output_dir, "development_history.jsonl")
    development_steps = 0
    dev_epoch = 0
    development_time = 0.0
    dev_sample_hashes = []
    dev_crop_hashes = []
    loss_scale_warnings = []
    with open(history_path, "w", encoding="utf-8") as history:
        while development_steps < max_full_steps:
            remaining = max_full_steps - development_steps
            train_result = _train_limited_epoch(
                dev_model, dev_optimizer, dev_scheduler, dev_loader,
                dev_epoch, remaining, clip_grad=clip_grad,
            )
            if train_result["optimizer_steps"] < 1:
                raise RuntimeError("development phase made no optimizer update")
            development_steps += train_result["optimizer_steps"]
            development_time += train_result["time"]
            dev_sample_hashes.append(train_result["sample_order_hash"])
            dev_crop_hashes.append(train_result["crop_trace_hash"])
            guard.require_validation()
            validation = evaluate(
                dev_model, validation_loader, eval_seed=validation_seed
            )
            selection_key = clean_selection_key(
                validation, VSFT_SELECTION_PROTOCOL
            )
            improved = (
                selection_key is not None
                and (best_key is None or selection_key > best_key)
            )
            record = {
                "development_epoch": int(dev_epoch),
                "cumulative_optimizer_steps": int(development_steps),
                "train_mse": train_result["mse"],
                "train_objective": train_result["objective"],
                "train_coef": train_result["coef"],
                "train_components": train_result["components"],
                "validation": _json_ready_evaluation(validation),
                "selection_eligible": selection_key is not None,
                "is_selected": bool(improved),
            }
            ratio = train_result["components"].get(
                "rubric_loss_scale_ratio", 0.0
            )
            if ratio > 1.0:
                warning = {
                    "phase": "development",
                    "epoch": int(dev_epoch),
                    "rubric_loss_scale_ratio": float(ratio),
                    "warning": "LOSS_SCALE_WARNING",
                }
                loss_scale_warnings.append(warning)
                record["loss_scale_warning"] = warning
            if improved:
                best_key = selection_key
                selected_record = record
                payload = _phase_checkpoint_payload(
                    dev_model, dev_optimizer, dev_scheduler,
                    task, seed, split_seed, "development",
                    development_steps, dev_epoch, split,
                    full_config or {}, extra={"selected_record": record},
                )
                save_checkpoint(selected_path, payload)
            _write_history_record(history, record)
            log_func(
                "VSFTDev[{}/{}] Steps {}/{} TrainMSE {:.6f} "
                "ValMSE {:.6f} ValCoef {:.2f} ValStd {:.6f} "
                "GTStd {:.6f} Ratio {:.4f} Collapse {} {}{}".format(
                    dev_epoch,
                    int(math.ceil(max_full_steps / dev_steps_per_epoch)),
                    development_steps, max_full_steps,
                    train_result["mse"], validation["mse"],
                    validation["srcc"] * 100,
                    validation["prediction_std"],
                    validation["ground_truth_std"],
                    validation["std_ratio"],
                    validation["score_collapse"],
                    _format_loss_components(train_result["components"]),
                    "SELECTED" if improved else "",
                )
            )
            dev_epoch += 1

    if selected_record is None:
        failure = {
            "status": "development_selection_failed",
            "task": task,
            "method": method,
            "seed": int(seed),
            "max_full_steps": int(max_full_steps),
            "test_evaluations": 0,
        }
        _write_json(os.path.join(output_dir, "vsft_failure.json"), failure)
        return failure

    selected_steps = int(selected_record["cumulative_optimizer_steps"])
    _write_json(os.path.join(output_dir, "development_selection.json"), {
        "task": task,
        "method": method,
        "seed": int(seed),
        "selection_protocol": VSFT_SELECTION_PROTOCOL,
        "selected_optimizer_steps": selected_steps,
        "selected_dev_epoch": int(selected_record["development_epoch"]),
        "selected_validation": selected_record["validation"],
        "max_full_steps": int(max_full_steps),
        "steps_per_full_epoch": int(steps_per_full_epoch),
        "steps_per_development_epoch": int(dev_steps_per_epoch),
    })

    # Phase B is deliberately rebuilt; no Phase-A state is loaded here.
    guard.start_fulltrain()
    del dev_model, dev_optimizer, dev_scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    (
        model, optimizer, scheduler, full_initialization_seed,
        full_initial_pamfn_hash, full_initial_score_head_hash,
        full_initial_full_hash,
    ) = _build_initialized_model(
        task, seed, fulltrain_model_config,
        optimizer_config, scheduler_config,
    )
    if full_initialization_seed != initialization_seed:
        raise AssertionError("Phase A/B initialization seeds differ")
    if full_initial_pamfn_hash != dev_initial_pamfn_hash:
        raise AssertionError("Phase A/B initial PAMFN states differ")
    if full_initial_score_head_hash != dev_initial_score_head_hash:
        raise AssertionError("Phase A/B initial score heads differ")
    full_loader, full_ids, full_sampler_seed, full_crop_seed = (
        build_full_train_loader(dataset_config, split, seed, split_seed)
    )
    model.to(device)
    fulltrain_steps = 0
    full_epoch = 0
    fulltrain_time = 0.0
    full_sample_hashes = []
    full_crop_hashes = []
    while fulltrain_steps < selected_steps:
        train_result = _train_limited_epoch(
            model, optimizer, scheduler, full_loader, full_epoch,
            selected_steps - fulltrain_steps, clip_grad=clip_grad,
        )
        if train_result["optimizer_steps"] < 1:
            raise RuntimeError("full-train phase made no optimizer update")
        fulltrain_steps += train_result["optimizer_steps"]
        fulltrain_time += train_result["time"]
        full_sample_hashes.append(train_result["sample_order_hash"])
        full_crop_hashes.append(train_result["crop_trace_hash"])
        ratio = train_result["components"].get(
            "rubric_loss_scale_ratio", 0.0
        )
        if ratio > 1.0:
            loss_scale_warnings.append({
                "phase": "fulltrain",
                "epoch": int(full_epoch),
                "rubric_loss_scale_ratio": float(ratio),
                "warning": "LOSS_SCALE_WARNING",
            })
        log_func(
            "VSFTFull[{}] Steps {}/{} TrainMSE {:.6f} {}".format(
                full_epoch, fulltrain_steps, selected_steps,
                train_result["mse"],
                _format_loss_components(train_result["components"]),
            )
        )
        full_epoch += 1
    if fulltrain_steps != selected_steps:
        raise AssertionError("full-train optimizer step budget mismatch")

    final_path = os.path.join(output_dir, "fulltrain_final.pt")
    final_payload = _phase_checkpoint_payload(
        model, optimizer, scheduler, task, seed, split_seed,
        "fulltrain", fulltrain_steps, full_epoch - 1, split,
        full_config or {}, thresholds=fulltrain_model_config[
            "model_conf"
        ].get("ordinal_quality_thresholds", ()), extra={
            "selected_optimizer_steps": selected_steps,
            "official_train_ids": full_ids,
        },
    )
    save_checkpoint(final_path, final_payload)
    final_state_hash = state_dict_sha256(final_payload["state_dict"])

    # Reload the exact formal checkpoint and perform one test evaluation.
    load_checkpoint(
        final_path, model, expected_task=task, expected_seed=seed
    )
    model.to(device)
    guard.start_test()
    test_guard.mark_training_complete()
    guard.require_test()
    test_loader = build_clean_test_loader(
        dataset_config, split, guard=test_guard
    )
    final_test = evaluate(model, test_loader, eval_seed=test_seed)
    _write_predictions(
        os.path.join(output_dir, "final_test_predictions.csv"),
        split["test_ids"], final_test,
    )
    test_metrics = _json_ready_evaluation(final_test)
    test_metrics.update({
        "checkpoint": "fulltrain_final.pt",
        "test_evaluations": int(guard.test_evaluations),
    })
    _write_json(
        os.path.join(output_dir, "final_test_metrics.json"), test_metrics
    )

    split_hash = canonical_hash(split)
    integrity = {
        "task": task,
        "method": method,
        "seed": int(seed),
        "phase_b_loaded_phase_a_weights": False,
        "phase_a_initial_pamfn_hash": dev_initial_pamfn_hash,
        "phase_b_initial_pamfn_hash": full_initial_pamfn_hash,
        "initial_pamfn_hash_match": (
            dev_initial_pamfn_hash == full_initial_pamfn_hash
        ),
        "initial_score_head_hash_match": (
            dev_initial_score_head_hash == full_initial_score_head_hash
        ),
        "phase_a_initial_full_state_hash": dev_initial_full_hash,
        "phase_b_initial_full_state_hash": full_initial_full_hash,
        "phase_b_uses_all_official_train_ids": set(full_ids) == set(
            official_train_ids
        ),
        "phase_a_validation_returned_to_phase_b": set(
            split["validation_ids"]
        ).issubset(set(full_ids)),
        "official_test_excluded_from_training": not bool(
            set(split["test_ids"]) & set(full_ids)
        ),
        "test_access_before_fulltrain": 0,
        "test_evaluations": int(guard.test_evaluations),
        "selected_optimizer_steps": selected_steps,
        "actual_optimizer_steps": fulltrain_steps,
        "optimizer_step_budget_exact": fulltrain_steps == selected_steps,
        "fulltrain_checkpoint_state_hash": final_state_hash,
        "git_commit_available": git_commit != "unavailable",
    }
    _write_json(os.path.join(output_dir, "protocol_integrity.json"), integrity)
    trace = {
        "task": task,
        "method": method,
        "seed": int(seed),
        "split_seed": int(split_seed),
        "split_hash": split_hash,
        "train_ids_hash": canonical_hash(split["train_ids"]),
        "validation_ids_hash": canonical_hash(split["validation_ids"]),
        "test_ids_hash": canonical_hash(split["test_ids"]),
        "official_full_train_ids_hash": canonical_hash(full_ids),
        "initial_pamfn_state_hash": full_initial_pamfn_hash,
        "initial_score_head_hash": full_initial_score_head_hash,
        "initialization_seed": initialization_seed,
        "development_sampler_seed": dev_sampler_seed,
        "development_crop_seed": dev_crop_seed,
        "fulltrain_sampler_seed": full_sampler_seed,
        "fulltrain_crop_seed": full_crop_seed,
        "development_sample_order_hash": canonical_hash(dev_sample_hashes),
        "development_crop_trace_hash": canonical_hash(dev_crop_hashes),
        "fulltrain_sample_order_hash": canonical_hash(full_sample_hashes),
        "fulltrain_crop_trace_hash": canonical_hash(full_crop_hashes),
        "optimizer_config_hash": canonical_hash(optimizer_config),
        "scheduler_config_hash": canonical_hash(scheduler_config),
        "config_hash": canonical_hash(full_config or {}),
        "modality_checkpoint_hashes": _modality_checkpoint_hashes(
            fulltrain_model_config
        ),
        "git_commit": git_commit,
        "deterministic_settings": deterministic_settings,
    }
    _write_json(os.path.join(output_dir, "fairness_trace.json"), trace)
    result = {
        "status": "complete",
        "task": task,
        "method": method,
        "seed": int(seed),
        "selected_dev_epoch": int(selected_record["development_epoch"]),
        "selected_optimizer_steps": selected_steps,
        "development_validation": selected_record["validation"],
        "fulltrain_optimizer_steps": fulltrain_steps,
        "final_test": test_metrics,
        "parameter_count": total_parameters,
        "auxiliary_parameter_count": auxiliary_parameters,
        "development_training_time": development_time,
        "fulltrain_training_time": fulltrain_time,
        "protocol_integrity": integrity,
        "loss_scale_warnings": loss_scale_warnings,
    }
    _write_json(os.path.join(output_dir, "vsft_result.json"), result)
    log_func(
        "VSFT final: selected_steps={} test_coef={:.2f} test_mse={:.6f}".format(
            selected_steps, final_test["srcc"] * 100, final_test["mse"]
        )
    )
    return result
