"""Leakage-free validation selection for the original single-task PAMFN."""

import contextlib
import csv
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from datasets import AQADataset
from pipeline import (
    _format_loss_components,
    _prepare_batch,
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
    train_epoch,
)
from utils.reproducibility import (
    canonical_hash,
    enable_deterministic_training,
    file_sha256,
    isolated_rng,
    restore_rng_state,
    rng_state,
    stable_seed,
    state_dict_sha256,
)


SCORE_COLLAPSE_STD_THRESHOLD = 0.02
SCORE_COLLAPSE_RANGE_THRESHOLD = 0.05
SELECTION_PROTOCOLS = ("srcc_only", "collapse_guarded_srcc")


def score_collapsed(prediction_std, prediction_min, prediction_max):
    """Frozen Clean-v1 severe score-collapse definition."""
    return bool(
        prediction_std < SCORE_COLLAPSE_STD_THRESHOLD
        or prediction_max - prediction_min
        < SCORE_COLLAPSE_RANGE_THRESHOLD
    )


def clean_selection_key(validation, protocol):
    """Return a comparable key, or None for an ineligible epoch."""
    if protocol not in SELECTION_PROTOCOLS:
        raise ValueError(f"unknown Clean selection protocol: {protocol}")
    srcc = float(validation["srcc"])
    if not np.isfinite(srcc):
        return None
    if protocol == "srcc_only":
        return (srcc * 100,)
    if bool(validation["score_collapse"]):
        return None
    # Current Clean logs print validation SRCC as percent with two decimals.
    # MSE is therefore only a tie-break when that logged value is identical.
    return (round(srcc * 100, 2), -float(validation["mse"]))


def select_best_history_record(records, protocol):
    selected = None
    selected_key = None
    for record in records:
        key = clean_selection_key(record["validation"], protocol)
        if key is not None and (selected_key is None or key > selected_key):
            selected = record
            selected_key = key
    return selected, selected_key


def _worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    dataset = info.dataset
    seed = stable_seed(
        dataset.dataset_name, dataset.training_seed,
        dataset.split_seed, dataset.epoch, worker_id, "worker",
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EpochDeterministicSampler(torch.utils.data.Sampler):
    def __init__(self, data_source, base_seed):
        self.data_source = data_source
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(stable_seed(
            self.base_seed, self.epoch, "sampler"
        ))
        return iter(torch.randperm(
            len(self.data_source), generator=generator
        ).tolist())

    def __len__(self):
        return len(self.data_source)


def build_clean_train_validation_loaders(
        dataset_kwargs, split, training_seed=0, split_seed=0):
    common = dict(dataset_kwargs)
    batch_size = common.pop("batch_size", 32)
    num_workers = common.pop("num_workers", 2)
    task = split["task"]
    data_seed = stable_seed(
        task, training_seed, split_seed, "train_loader"
    )
    crop_seed = stable_seed(
        task, training_seed, split_seed, "crop"
    )
    train_dataset = AQADataset(
        **common, is_train=True, label_split="train",
        sample_ids=split["train_ids"], sequence_sampling="legacy",
        squeeze_rgb_feat="mean", deterministic_crop_seed=crop_seed,
        training_seed=training_seed, split_seed=split_seed,
    )
    train_dataset.dataset_name = task
    validation_dataset = AQADataset(
        **common, is_train=False, label_split="train",
        sample_ids=split["validation_ids"], sequence_sampling="legacy",
        squeeze_rgb_feat="mean",
    )
    sampler = EpochDeterministicSampler(train_dataset, data_seed)
    return (
        DataLoader(
            train_dataset, batch_size=batch_size, shuffle=False,
            pin_memory=False, num_workers=num_workers,
            sampler=sampler, worker_init_fn=_worker_init,
        ),
        DataLoader(
            validation_dataset, batch_size=1, shuffle=False,
            pin_memory=False, num_workers=num_workers,
        ), data_seed, crop_seed,
    )


class TestAccessGuard:
    def __init__(self):
        self.training_complete = False

    def mark_training_complete(self):
        self.training_complete = True

    def require_training_complete(self):
        if not self.training_complete:
            raise RuntimeError(
                "test loader access before training completion"
            )


def build_clean_test_loader(dataset_kwargs, split, guard=None):
    """Construct the test loader only after validation selection is over."""
    if guard is not None:
        guard.require_training_complete()
    common = dict(dataset_kwargs)
    common.pop("batch_size", None)
    num_workers = common.pop("num_workers", 2)
    dataset = AQADataset(
        **common, is_train=False, label_split="test",
        sample_ids=split["test_ids"], sequence_sampling="legacy",
        squeeze_rgb_feat="mean",
    )
    return DataLoader(
        dataset, batch_size=1, shuffle=False,
        pin_memory=False, num_workers=num_workers,
    )


def _safe_srcc(predictions, labels):
    value, _ = spearmanr(predictions, labels)
    return float(value)


def _safe_pearson(predictions, labels):
    if np.std(predictions) <= 1e-12 or np.std(labels) <= 1e-12:
        return float("nan")
    value, _ = pearsonr(predictions, labels)
    return float(value)


def evaluate(
        model, dataloader, include_coral=True, eval_seed=None):
    model.eval()
    previous_coral_diagnostics = getattr(
        model, "coral_diagnostics", False
    )
    if hasattr(model, "coral_diagnostics"):
        model.coral_diagnostics = bool(
            include_coral
            and getattr(model, "ordinal_coral_weight", 0) > 0
        )
    previous_rubric_diagnostics = getattr(
        model, "rubric_diagnostics", False
    )
    if hasattr(model, "rubric_diagnostics"):
        model.rubric_diagnostics = getattr(
            model, "rubric_mode", "none"
        ) != "none"
    device = next(model.parameters()).device
    predictions = []
    labels = []
    coral_grades = []
    coral_logits_rows = []
    prototype_probabilities = []
    prototype_logits = []
    rubric_prediction_rows = []
    rubric_target_rows = []
    rubric_mask_rows = []
    rubric_rule_rows = []
    scorer_video_rows = []
    start = time.time()
    seed_context = (
        isolated_rng(eval_seed)
        if eval_seed is not None else contextlib.nullcontext()
    )
    with seed_context:
        with torch.no_grad():
            for batch in dataloader:
                model_input, label, metadata, rubric_labels = _prepare_batch(
                    batch, device, return_metadata=True,
                    return_rubric=True,
                )
                prediction, info = model(model_input)
                predictions.extend(
                    prediction.detach().cpu().reshape(-1).tolist()
                )
                labels.extend(label.detach().cpu().reshape(-1).tolist())
                if "scorer_diagnostics" in info:
                    diagnostics = info["scorer_diagnostics"]
                    weights = diagnostics["weights"].detach().cpu().numpy()
                    masks = diagnostics["valid_mask"].detach().cpu().numpy()
                    evidence = diagnostics[
                        "local_evidence"
                    ].detach().cpu().numpy()
                    sample_ids = [str(value) for value in metadata]
                    for sample_index, sample_id in enumerate(sample_ids):
                        valid = masks[sample_index].astype(bool)
                        current_weights = weights[sample_index][valid]
                        current_evidence = evidence[sample_index][valid]
                        entropy = -float(np.sum(
                            current_weights * np.log(
                                np.clip(current_weights, 1e-12, None)
                            )
                        ))
                        valid_count = int(valid.sum())
                        normalized_entropy = (
                            entropy / np.log(valid_count)
                            if valid_count > 1 else 0.0
                        )
                        ordered = np.sort(current_weights)[::-1]
                        row = {
                            "sample_id": sample_id,
                            "valid_segment_count": valid_count,
                            "attention_weight_sum": float(
                                weights[sample_index].sum()
                            ),
                            "padded_weight_sum": float(
                                weights[sample_index][~valid].sum()
                            ),
                            "attention_normalized_entropy": float(
                                normalized_entropy
                            ),
                            "top1_weight": float(ordered[0]),
                            "top3_weight_sum": float(
                                ordered[:3].sum()
                            ),
                            "effective_segment_count": float(
                                np.exp(entropy)
                            ),
                            "effective_segment_ratio": float(
                                np.exp(entropy) / valid_count
                            ),
                            "temporal_evidence_mean": float(
                                current_evidence.mean()
                            ),
                            "temporal_evidence_std": float(
                                current_evidence.std()
                            ),
                            "temporal_residual": float(
                                diagnostics["temporal_residual"][
                                    sample_index
                                ].detach().cpu()
                            ),
                            "global_logit": float(
                                diagnostics["global_logit"][
                                    sample_index
                                ].detach().cpu()
                            ),
                            "final_logit": float(
                                diagnostics["final_logit"][
                                    sample_index
                                ].detach().cpu()
                            ),
                            "beta": float(
                                diagnostics["beta"][
                                    sample_index
                                ].detach().cpu()
                            ),
                        }
                        if "expected_enabled_ratio" in diagnostics:
                            enabled = diagnostics[
                                "expected_enabled_ratio"
                            ][sample_index].detach().cpu().numpy()[valid]
                            policy_entropy = diagnostics[
                                "normalized_policy_entropy"
                            ][sample_index].detach().cpu().numpy()[valid]
                            modal = diagnostics[
                                "expected_modality_weights"
                            ][sample_index].detach().cpu().numpy()[valid]
                            row.update({
                                "weight_vs_expected_enabled_srcc": _safe_srcc(
                                    current_weights, enabled
                                ),
                                "weight_vs_policy_entropy_srcc": _safe_srcc(
                                    current_weights, policy_entropy
                                ),
                                "weight_vs_rgb_srcc": _safe_srcc(
                                    current_weights, modal[:, 0]
                                ),
                                "weight_vs_flow_srcc": _safe_srcc(
                                    current_weights, modal[:, 1]
                                ),
                                "weight_vs_audio_srcc": _safe_srcc(
                                    current_weights, modal[:, 2]
                                ),
                            })
                        scorer_video_rows.append(row)
                if (
                        rubric_labels is not None
                        and "rubric_predictions" in info):
                    normalized = info["rubric_predictions"]
                    raw = model.rubric_auxiliary.raw_predictions(normalized)
                    targets = torch.stack([
                        rubric_labels[name].reshape(-1).to(
                            device=raw.device, dtype=raw.dtype
                        )
                        for name in model.rubric_factor_names
                    ], dim=1)
                    mask = rubric_labels["factor_mask"].to(
                        device=raw.device, dtype=raw.dtype
                    )
                    rubric_prediction_rows.append(raw.cpu())
                    rubric_target_rows.append(targets.cpu())
                    rubric_mask_rows.append(mask.cpu())
                    if model.rubric_rule_available:
                        rubric_rule_rows.append(
                            model.rubric_auxiliary.rule_total_normalized(
                                normalized, model.rubric_total_scale
                            ).cpu()
                        )
                if (
                        include_coral
                        and getattr(
                            model, "ordinal_coral_weight", 0
                        ) > 0):
                    logits = model._coral_logits(
                        info["quality_embedding"]
                    )
                    coral_grades.extend(
                        (logits >= 0).sum(dim=1).cpu().tolist()
                    )
                    coral_logits_rows.append(logits.cpu())
                if hasattr(model, "quality_prototypes"):
                    prototypes = torch.nn.functional.normalize(
                        model.quality_prototypes, dim=1
                    )
                    logits = (
                        info["quality_embedding"] @ prototypes.t()
                        / model.ordinal_prototype_temperature
                    )
                    prototype_logits.append(logits.cpu())
                    prototype_probabilities.append(
                        torch.softmax(logits, dim=1).cpu()
                    )
    prediction = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    residual = prediction - target
    result = {
        "srcc": _safe_srcc(prediction, target),
        "mse": float(np.mean(residual ** 2)),
        "mae": float(np.mean(np.abs(residual))),
        "signed_bias": float(np.mean(residual)),
        "prediction_mean": float(np.mean(prediction)),
        "prediction_std": float(np.std(prediction)),
        "prediction_min": float(np.min(prediction)),
        "prediction_max": float(np.max(prediction)),
        "ground_truth_mean": float(np.mean(target)),
        "ground_truth_std": float(np.std(target)),
        "time": time.time() - start,
        "predictions": predictions,
        "labels": labels,
    }
    result["std_ratio"] = (
        result["prediction_std"]
        / max(result["ground_truth_std"], 1e-12)
    )
    prediction_range = (
        result["prediction_max"] - result["prediction_min"]
    )
    result["score_collapse"] = score_collapsed(
        result["prediction_std"],
        result["prediction_min"], result["prediction_max"],
    )
    if coral_grades:
        cumulative_logits = torch.cat(coral_logits_rows).numpy()
        grade_target = np.digitize(
            target, model.ordinal_thresholds.cpu().numpy()
        )
        cumulative_target = grade_target[:, None] >= np.arange(
            1, model.ordinal_num_grades
        )[None, :]
        cumulative_accuracy = (
            (cumulative_logits >= 0) == cumulative_target
        ).mean(axis=0)
        counts = np.bincount(
            np.asarray(coral_grades, dtype=np.int64),
            minlength=model.ordinal_num_grades,
        )
        thresholds = model.coral_thresholds().detach().cpu().numpy()
        gaps = np.diff(thresholds)
        result["coral"] = {
            "predicted_grade_counts": counts.tolist(),
            "thresholds": thresholds.tolist(),
            "threshold_gaps": gaps.tolist(),
            "rank_consistency_violation": int(np.sum(gaps <= 0)),
            "cumulative_binary_accuracy": (
                cumulative_accuracy.tolist()
            ),
        }
    if prototype_probabilities:
        probability = torch.cat(prototype_probabilities).numpy()
        logits = torch.cat(prototype_logits).numpy()
        hard = probability.argmax(axis=1)
        hard_counts = np.bincount(
            hard, minlength=model.ordinal_num_grades
        )
        grades = np.arange(
            1, model.ordinal_num_grades + 1,
            dtype=np.float64,
        )
        expected = (probability * grades[None, :]).sum(axis=1)
        true_grade = np.digitize(
            target, model.ordinal_thresholds.cpu().numpy()
        )
        true_counts = np.bincount(
            true_grade, minlength=model.ordinal_num_grades
        )
        prototypes = torch.nn.functional.normalize(
            model.quality_prototypes.detach().cpu(), dim=1
        )
        similarity = (prototypes @ prototypes.t()).numpy()
        off_diagonal = similarity[
            ~np.eye(model.ordinal_num_grades, dtype=bool)
        ]
        result["prototype"] = {
            "true_grade_counts": true_counts.tolist(),
            "hard_grade_counts": hard_counts.tolist(),
            "soft_expected_grade_mean": float(expected.mean()),
            "soft_expected_grade_std": float(expected.std()),
            "mean_probability_by_grade": probability.mean(0).tolist(),
            "mean_logit_by_grade": logits.mean(0).tolist(),
            "max_prototype_cosine": float(off_diagonal.max()),
            "geometric_collapse": bool(off_diagonal.max() >= 0.98),
            "hard_occupancy_collapse": bool(
                hard_counts.max() / max(hard_counts.sum(), 1) > 0.90
            ),
            "soft_collapse": bool(expected.std() < 0.10),
        }
        if hasattr(model, "ordinal_grade_centers"):
            centers = model.ordinal_grade_centers.detach().cpu().numpy()
            expected_score = (
                probability * centers[None, :]
            ).sum(axis=1)
            result["prototype"]["grade_centers"] = centers.tolist()
            result["prototype"]["proto_expected_score_mean"] = float(
                expected_score.mean()
            )
            result["prototype"]["proto_expected_score_std"] = float(
                expected_score.std()
            )
            result["prototype_score_alignment"] = {
                "expected_vs_ground_truth_srcc": _safe_srcc(
                    expected_score, target
                ),
                "expected_vs_ground_truth_mse": float(np.mean(
                    (expected_score - target) ** 2
                )),
                "expected_vs_main_score_srcc": _safe_srcc(
                    expected_score, prediction
                ),
                "expected_vs_main_score_pearson": _safe_pearson(
                    expected_score, prediction
                ),
            }
    if rubric_prediction_rows:
        rubric_prediction = torch.cat(rubric_prediction_rows).numpy()
        rubric_target = torch.cat(rubric_target_rows).numpy()
        rubric_mask = torch.cat(rubric_mask_rows).numpy() > 0
        factor_metrics = {}
        for index, name in enumerate(model.rubric_factor_names):
            valid = rubric_mask[:, index]
            predicted = rubric_prediction[valid, index]
            ground_truth = rubric_target[valid, index]
            residual = predicted - ground_truth
            factor_metrics[name] = {
                "srcc": _safe_srcc(predicted, ground_truth),
                "pearson": _safe_pearson(predicted, ground_truth),
                "mse": float(np.mean(residual ** 2)),
                "mae": float(np.mean(np.abs(residual))),
                "prediction_mean": float(np.mean(predicted)),
                "prediction_std": float(np.std(predicted)),
                "ground_truth_mean": float(np.mean(ground_truth)),
                "ground_truth_std": float(np.std(ground_truth)),
                "std_ratio": float(
                    np.std(predicted) / max(np.std(ground_truth), 1e-12)
                ),
                "sample_count": int(valid.sum()),
            }
        rubric_result = {
            "factor_metrics": factor_metrics,
            "normalization_stats": (
                model.rubric_auxiliary.normalization_stats()
            ),
        }
        if rubric_rule_rows:
            reconstructed = torch.cat(rubric_rule_rows).numpy()
            total_residual = reconstructed - target
            rubric_result["rule"] = {
                "reconstructed_total_mse": float(
                    np.mean(total_residual ** 2)
                ),
                "reconstructed_total_mae": float(
                    np.mean(np.abs(total_residual))
                ),
                "reconstructed_total_srcc": _safe_srcc(
                    reconstructed, target
                ),
            }
        result["rubric"] = rubric_result
    if scorer_video_rows:
        numeric_fields = (
            "attention_weight_sum", "padded_weight_sum",
            "attention_normalized_entropy", "top1_weight",
            "top3_weight_sum", "effective_segment_count",
            "effective_segment_ratio", "temporal_evidence_mean",
            "temporal_evidence_std", "temporal_residual",
            "global_logit", "final_logit", "beta",
        )
        result["scorer"] = {
            "per_video": scorer_video_rows,
            "mean": {
                name: float(np.nanmean([
                    row[name] for row in scorer_video_rows
                ]))
                for name in numeric_fields
            },
        }
    if hasattr(model, "coral_diagnostics"):
        model.coral_diagnostics = previous_coral_diagnostics
    if hasattr(model, "rubric_diagnostics"):
        model.rubric_diagnostics = previous_rubric_diagnostics
    return result


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _git_branch():
    try:
        return subprocess.check_output(
            ["git", "branch", "--show-current"],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).strip() or "detached"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _git_diff_stat():
    try:
        return subprocess.check_output(
            ["git", "diff", "--stat"],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _scheduler_state(scheduler):
    if scheduler is None:
        return None
    state_dict = getattr(scheduler, "state_dict", None)
    return state_dict() if state_dict is not None else None


def checkpoint_payload(
        model, optimizer, scheduler, epoch, seed, split_seed,
        split, best_validation_metric, full_config,
        history_record=None):
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": _scheduler_state(scheduler),
        "epoch": int(epoch),
        "seed": int(seed),
        "split_seed": int(split_seed),
        "task": split["task"],
        "split_ids": {
            "train_ids": split["train_ids"],
            "validation_ids": split["validation_ids"],
            "test_ids": split["test_ids"],
        },
        "thresholds": split["thresholds"],
        "best_validation_metric": float(best_validation_metric),
        "rng_states": rng_state(),
        "git_commit": _git_commit(),
        "config": full_config,
    }
    if history_record is not None:
        payload["history_record"] = history_record
    return payload


def save_checkpoint(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
        path, model, optimizer=None, scheduler=None,
        restore_rng=False, expected_task=None, expected_seed=None):
    try:
        payload = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if (
            expected_task is not None
            and payload.get("task") != expected_task):
        raise ValueError(
            "checkpoint task mismatch: expected {}, got {}".format(
                expected_task, payload.get("task", "unavailable")
            )
        )
    if (
            expected_seed is not None
            and payload.get("seed") != expected_seed):
        raise ValueError(
            "checkpoint seed mismatch: expected {}, got {}".format(
                expected_seed, payload.get("seed", "unavailable")
            )
        )
    model.load_state_dict(payload["state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if (
            scheduler is not None
            and payload.get("scheduler_state") is not None
            and hasattr(scheduler, "load_state_dict")):
        scheduler.load_state_dict(payload["scheduler_state"])
    if restore_rng:
        restore_rng_state(payload.get("rng_states"))
    return payload


def _json_ready_evaluation(result):
    return {
        key: value for key, value in result.items()
        if key not in ("predictions", "labels")
    }


def _write_json(path, value):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _write_predictions(path, sample_ids, evaluation):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "ground_truth", "prediction"))
        for row in zip(
                sample_ids, evaluation["labels"],
                evaluation["predictions"]):
            writer.writerow(row)
    os.replace(temporary, path)


def _pamfn_parameter(name):
    return not name.startswith((
        "quality_projector.", "quality_classifier.",
        "coral_", "quality_prototypes", "quality_axis",
        "ordinal_thresholds", "ordinal_grade_centers",
        "rubric_auxiliary.", "temporal_scorer.",
    ))


def _score_head_parameter(name):
    return name.startswith("fc.")


def _modality_checkpoint_hashes(model_config):
    config = model_config["model_conf"]
    directory = config["ckpt_dir"]
    task = config["dataset_name"]
    result = {}
    for modality, key in (
            ("rgb", "rgb_ckpt_name"),
            ("flow", "flow_ckpt_name"),
            ("audio", "audio_ckpt_name")):
        path = os.path.join(
            directory, f"{task}_{modality}_{config[key]}.pth"
        )
        result[modality] = {
            "path": path,
            "sha256": file_sha256(path),
        }
    return result


def _trace_callback(trace, epoch, metadata, dataset):
    sample_ids = [str(value) for value in metadata]
    while len(trace["epochs"]) <= epoch:
        trace["epochs"].append({
            "epoch": len(trace["epochs"]),
            "sample_order": [],
            "crop_trace": [],
        })
    record = trace["epochs"][epoch]
    record["sample_order"].extend(sample_ids)
    record["crop_trace"].extend([
        list(dataset.crop_trace_entry(sample_id))
        for sample_id in sample_ids
    ])


def _seal_trace_epoch(record):
    if "sample_order_hash" in record:
        return
    record["sample_order_hash"] = canonical_hash(
        record.pop("sample_order")
    )
    record["crop_trace_hash"] = canonical_hash(
        record.pop("crop_trace")
    )


def _rebuild_trace_epochs(trace, train_loader, completed_epochs):
    dataset = train_loader.dataset
    sampler = train_loader.sampler
    for epoch in range(completed_epochs):
        set_epoch = getattr(dataset, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)
        sampler_set_epoch = getattr(sampler, "set_epoch", None)
        if sampler_set_epoch is not None:
            sampler_set_epoch(epoch)
        sample_ids = [
            str(dataset.labels[index][0]) for index in sampler
        ]
        record = {
            "epoch": epoch,
            "sample_order": sample_ids,
            "crop_trace": [
                list(dataset.crop_trace_entry(sample_id))
                for sample_id in sample_ids
            ],
        }
        _seal_trace_epoch(record)
        trace["epochs"].append(record)


def _finalize_trace(trace, path):
    for record in trace["epochs"]:
        _seal_trace_epoch(record)
    trace["training_time"] = float(trace["training_time"])
    _write_json(path, trace)


def _read_history(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return records


def _write_history(path, records):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    os.replace(temporary, path)


def _validate_resume_payload(
        payload, split, seed, split_seed, full_config=None):
    if payload.get("task") != split["task"]:
        raise ValueError("resume checkpoint task mismatch")
    if payload.get("seed") != int(seed):
        raise ValueError("resume checkpoint seed mismatch")
    if payload.get("split_seed") != int(split_seed):
        raise ValueError("resume checkpoint split seed mismatch")
    expected_ids = {
        "train_ids": split["train_ids"],
        "validation_ids": split["validation_ids"],
        "test_ids": split["test_ids"],
    }
    if payload.get("split_ids") != expected_ids:
        raise ValueError("resume checkpoint split IDs mismatch")
    if not np.allclose(
            payload.get("thresholds", ()), split["thresholds"],
            rtol=0, atol=1e-12):
        raise ValueError("resume checkpoint thresholds mismatch")
    saved_config = payload.get("config", {})
    current_config = full_config or {}
    for key in (
            "dataset_config", "model_config",
            "optimizer_config", "scheduler_config"):
        if saved_config.get(key) != current_config.get(key):
            raise ValueError(
                "resume checkpoint {} mismatch".format(key)
            )


def _resume_history(path, payload):
    checkpoint_epoch = int(payload["epoch"])
    records = _read_history(path)
    records = [
        record for record in records
        if int(record.get("epoch", -1)) <= checkpoint_epoch
    ]
    expected_epochs = list(range(len(records)))
    actual_epochs = [int(record.get("epoch", -1)) for record in records]
    if actual_epochs != expected_epochs:
        raise ValueError("resume validation history is not contiguous")
    if len(records) == checkpoint_epoch:
        saved_record = payload.get("history_record")
        if (
                saved_record is None
                or int(saved_record.get("epoch", -1)) != checkpoint_epoch):
            raise ValueError(
                "resume checkpoint is ahead of validation history"
            )
        records.append(saved_record)
    if len(records) != checkpoint_epoch + 1:
        raise ValueError(
            "resume checkpoint/history epoch mismatch"
        )
    _write_history(path, records)
    return records


def go_clean(
        model_config, optimizer_config, scheduler_config,
        dataset_config, epoch_num, split, output_dir, seed=0,
        split_seed=0, clip_grad=False, full_config=None,
        log_func=None, method="base", fairness_trace_path="",
        resume=False, selection_protocol="srcc_only",
        max_optimizer_steps_per_epoch=None):
    """Train/validate, then load one checkpoint and evaluate test once."""
    log_func = log_func or print
    if selection_protocol not in SELECTION_PROTOCOLS:
        raise ValueError(
            f"unknown Clean selection protocol: {selection_protocol}"
        )
    deterministic_settings = enable_deterministic_training()
    setup_seed(seed)
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    train_loader, validation_loader, data_seed, crop_seed = (
        build_clean_train_validation_loaders(
            dataset_config, split, seed, split_seed
        )
    )
    task = split["task"]
    validation_seed = stable_seed(
        task, seed, split_seed, "validation"
    )
    test_seed = stable_seed(task, seed, split_seed, "test")
    # Build every method from the same common PAMFN random stream. Auxiliary
    # modules may differ, but they are excluded from the common state hash.
    initialization_seed = stable_seed(
        task, seed, "pamfn_initialization"
    )
    setup_seed(initialization_seed)
    model = build_model(**model_config)
    state = model.state_dict()
    pamfn_hash = state_dict_sha256(state, _pamfn_parameter)
    score_head_hash = state_dict_sha256(
        state, _score_head_parameter
    )
    temporal_scorer = getattr(model, "temporal_scorer", None)
    initial_scorer_hash = (
        state_dict_sha256(temporal_scorer.state_dict())
        if temporal_scorer is not None else "not_applicable"
    )
    initial_beta = (
        float(temporal_scorer.beta.detach())
        if temporal_scorer is not None else None
    )
    setup_seed(stable_seed(task, seed, "training_stream"))
    optimizer = build_optimizer(
        model, model_name=model_config["model_name"],
        **optimizer_config,
    )
    scheduler = build_lr_scheduler(
        optimizer, **scheduler_config
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_parameters = sum(
        value.numel() for value in model.parameters()
    )
    trainable_parameters = sum(
        value.numel() for value in model.parameters()
        if value.requires_grad
    )
    pamfn_parameters = sum(
        value.numel() for name, value in model.named_parameters()
        if _pamfn_parameter(name)
    )
    best_coef = -float("inf")
    best_selection_key = None
    best_mse = float("inf")
    history_path = os.path.join(
        output_dir, "validation_history.jsonl"
    )
    best_filename = (
        "best_validation_srcc.pt"
        if selection_protocol == "srcc_only"
        else "best_validation_collapse_guarded_srcc.pt"
    )
    best_path = os.path.join(output_dir, best_filename)
    best_mse_path = os.path.join(
        output_dir, "best_validation_mse.pt"
    )
    last_path = os.path.join(output_dir, "last.pt")
    partial_trace_path = os.path.join(
        output_dir, "fairness_trace.partial.json"
    )
    trace = {
        "task": task,
        "seed": int(seed),
        "split_seed": int(split_seed),
        "method": method,
        "selection_protocol": selection_protocol,
        "split_hash": canonical_hash(split),
        "dataset_hash": split.get("dataset_checksum", "unavailable"),
        "train_ids_hash": canonical_hash(split["train_ids"]),
        "validation_ids_hash": canonical_hash(
            split["validation_ids"]
        ),
        "test_ids_hash": canonical_hash(split["test_ids"]),
        "initial_pamfn_state_hash": pamfn_hash,
        "initial_score_head_hash": score_head_hash,
        "initialization_seed": initialization_seed,
        "auxiliary_initialization_seed": initialization_seed,
        "modality_checkpoint_hashes": (
            _modality_checkpoint_hashes(model_config)
        ),
        "data_loader_generator_seed": data_seed,
        "sampler_seed_rule": (
            "sha256(data_loader_generator_seed,epoch,sampler)"
        ),
        "crop_seed": crop_seed,
        "worker_seed_rule": (
            "sha256(task,training_seed,split_seed,epoch,worker_id,worker)"
        ),
        "validation_gumbel_seed": validation_seed,
        "test_gumbel_seed": test_seed,
        "optimizer_config_hash": canonical_hash(optimizer_config),
        "scheduler_config_hash": canonical_hash(scheduler_config),
        "config_hash": canonical_hash(full_config or {}),
        "git_branch": _git_branch(),
        "training_epochs": int(epoch_num),
        "git_commit": _git_commit(),
        "git_diff_stat": _git_diff_stat(),
        "initial_temporal_scorer_state_hash": initial_scorer_hash,
        "initial_scorer_beta": initial_beta,
        "deterministic_settings": deterministic_settings,
        "epochs": [],
        "training_time": 0.0,
        "total_parameter_count": total_parameters,
        "trainable_parameter_count": trainable_parameters,
        "auxiliary_parameter_count": (
            total_parameters - pamfn_parameters
        ),
    }
    test_guard = TestAccessGuard()
    start_epoch = 0
    history_records = []
    if resume:
        if not os.path.exists(last_path):
            raise FileNotFoundError(
                "Clean resume requested but last.pt is missing: "
                + last_path
            )
        payload = load_checkpoint(
            last_path, model, optimizer=optimizer,
            scheduler=scheduler, restore_rng=True,
            expected_task=task, expected_seed=seed,
        )
        _validate_resume_payload(
            payload, split, seed, split_seed, full_config
        )
        model.to(device)
        history_records = _resume_history(history_path, payload)
        start_epoch = int(payload["epoch"]) + 1
        if start_epoch >= epoch_num:
            raise ValueError(
                "Clean resume checkpoint already reached configured epochs"
            )
        selected, best_selection_key = select_best_history_record(
            history_records, selection_protocol
        )
        if selected is not None:
            best_coef = float(selected["validation"]["srcc"]) * 100
        best_mse = min(
            float(record["validation"]["mse"])
            for record in history_records
        )
        if selected is not None and not os.path.exists(best_path):
            raise FileNotFoundError(
                f"Clean resume {best_filename} is missing"
            )
        if not os.path.exists(best_mse_path):
            raise FileNotFoundError(
                "Clean resume best_validation_mse.pt is missing"
            )
        _rebuild_trace_epochs(trace, train_loader, start_epoch)
        log_func(
            "Clean resume: restored epoch {}; continuing at epoch {}"
            .format(start_epoch - 1, start_epoch)
        )
    elif os.path.exists(last_path):
        raise FileExistsError(
            "Clean output already contains last.pt; use --clean_resume "
            "or choose a new output directory"
        )

    history_mode = "a" if resume else "w"
    with open(history_path, history_mode, encoding="utf-8") as history:
        for epoch in range(start_epoch, epoch_num):
            epoch_start = time.time()
            train_result = train_epoch(
                model, optimizer, scheduler, train_loader, epoch,
                clip_grad=clip_grad,
                trace_callback=lambda value_epoch, metadata, dataset: (
                    _trace_callback(
                        trace, value_epoch, metadata, dataset
                    )
                ),
                max_optimizer_steps=max_optimizer_steps_per_epoch,
            )
            trace["training_time"] += time.time() - epoch_start
            validation = evaluate(
                model, validation_loader, eval_seed=validation_seed
            )
            validation_coef = validation["srcc"] * 100
            selection_key = clean_selection_key(
                validation, selection_protocol
            )
            improved = (
                selection_key is not None
                and (
                    best_selection_key is None
                    or selection_key > best_selection_key
                )
            )
            if improved:
                best_selection_key = selection_key
                best_coef = validation_coef
            mse_improved = validation["mse"] < best_mse
            if mse_improved:
                best_mse = validation["mse"]
            record = {
                "epoch": epoch,
                "train_mse": train_result["mse_x100"] / 100,
                "train_objective": (
                    train_result["objective_x100"] / 100
                ),
                "train_coef": train_result["coef"],
                "train_components": train_result["components"],
                "optimizer_steps": train_result["optimizer_steps"],
                "validation": _json_ready_evaluation(validation),
                "is_best_validation": improved,
                "selection_eligible": selection_key is not None,
                "selection_protocol": selection_protocol,
            }
            _seal_trace_epoch(trace["epochs"][epoch])
            payload = checkpoint_payload(
                model, optimizer, scheduler, epoch, seed,
                split_seed, split, best_coef,
                full_config or {}, history_record=record,
            )
            save_checkpoint(last_path, payload)
            if improved:
                save_checkpoint(best_path, payload)
            if mse_improved:
                save_checkpoint(best_mse_path, payload)
            history.write(json.dumps(record) + "\n")
            history.flush()
            _write_json(partial_trace_path, trace)
            if selection_protocol == "srcc_only":
                log_func(
                    "CleanEpoch[{}/{}] TrainMSE {:.6f} ValMSE {:.6f} "
                    "ValCoef {:.2f} {}{}".format(
                        epoch, epoch_num,
                        train_result["mse_x100"] / 100,
                        validation["mse"], validation_coef,
                        _format_loss_components(
                            train_result["components"]
                        ),
                        "BEST" if improved else "",
                    )
                )
            else:
                log_func(
                    "CleanV2Epoch[{}/{}] TrainMSE {:.6f} ValMSE "
                    "{:.6f} ValMAE {:.6f} ValBias {:.6f} ValCoef "
                    "{:.2f} ValStd {:.6f} GTStd {:.6f} Ratio {:.4f} "
                    "Collapse {} {}{}".format(
                        epoch, epoch_num,
                        train_result["mse_x100"] / 100,
                        validation["mse"], validation["mae"],
                        validation["signed_bias"], validation_coef,
                        validation["prediction_std"],
                        validation["ground_truth_std"],
                        validation["std_ratio"],
                        validation["score_collapse"],
                        _format_loss_components(
                            train_result["components"]
                        ),
                        "BEST" if improved else "",
                    )
                )

    # The test loader first comes into existence after epoch selection.
    if not os.path.exists(best_path):
        failure = {
            "status": "run_failed_by_score_collapse",
            "task": task,
            "method": method,
            "seed": int(seed),
            "selection_protocol": selection_protocol,
            "test_evaluations": 0,
        }
        _finalize_trace(
            trace, os.path.join(output_dir, "fairness_trace.json")
        )
        if os.path.exists(partial_trace_path):
            os.remove(partial_trace_path)
        _write_json(
            os.path.join(
                output_dir, "run_failed_by_score_collapse.json"
            ), failure,
        )
        log_func("Clean v2 failed: every validation epoch collapsed")
        return failure
    test_guard.mark_training_complete()
    load_checkpoint(
        best_path, model, restore_rng=True,
        expected_task=split["task"], expected_seed=seed,
    )
    model.to(device)
    test_loader = build_clean_test_loader(
        dataset_config, split, guard=test_guard
    )
    final_test = evaluate(
        model, test_loader, include_coral=True,
        eval_seed=test_seed,
    )
    _write_predictions(
        os.path.join(output_dir, "final_test_predictions.csv"),
        split["test_ids"], final_test,
    )
    metrics = _json_ready_evaluation(final_test)
    metrics["std_ratio"] = (
        metrics["prediction_std"]
        / max(metrics["ground_truth_std"], 1e-12)
    )
    metrics.update({
        "checkpoint": best_filename,
        "selection_metric": selection_protocol,
        "test_evaluations": 1,
    })
    trace_path = fairness_trace_path or os.path.join(
        output_dir, "fairness_trace.json"
    )
    trace["best_validation_epoch"] = int(
        load_checkpoint(best_path, model)["epoch"]
    )
    trace["best_checkpoint_state_hash"] = state_dict_sha256(
        load_checkpoint(best_path, model)["state_dict"]
    )
    if temporal_scorer is not None:
        trace["selected_temporal_scorer_state_hash"] = (
            state_dict_sha256(model.temporal_scorer.state_dict())
        )
        trace["selected_scorer_beta"] = float(
            model.temporal_scorer.beta.detach().cpu()
        )
    trace["peak_cuda_memory_bytes"] = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda" else 0
    )
    local_trace_path = os.path.join(
        output_dir, "fairness_trace.json"
    )
    _finalize_trace(trace, local_trace_path)
    if os.path.exists(partial_trace_path):
        os.remove(partial_trace_path)
    if os.path.abspath(trace_path) != os.path.abspath(local_trace_path):
        _write_json(trace_path, trace)
    # This is the run-completion marker used by the formal launcher. Write it
    # only after predictions, checkpoints, and both fairness traces exist.
    _write_json(
        os.path.join(output_dir, "final_test_metrics.json"), metrics
    )
    log_func(
        "Final one-shot test: Coef {:.2f} MSE {:.6f}".format(
            final_test["srcc"] * 100, final_test["mse"]
        )
    )
    return {
        "best_validation_coef": best_coef,
        "final_test": metrics,
        "output_dir": output_dir,
    }
