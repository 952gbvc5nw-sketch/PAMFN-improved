import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.temporal_scorer import FSTES_EVAL_MODES
from pipeline import _prepare_batch, build_model
from pipeline_clean import build_clean_test_loader, score_collapsed
from utils.reproducibility import isolated_rng


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
DIRECT_MODES = ("branch_off", "uniform_weight", "zero_fusion_state")
SHUFFLE_MODES = (
    "temporal_shuffle_state", "cross_video_shuffle_state",
)
PERMUTATION_SEEDS = tuple(range(1000, 1020))


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(value), indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def _read_predictions(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "sample_ids": [row["sample_id"] for row in rows],
        "labels": np.asarray(
            [float(row["ground_truth"]) for row in rows],
            dtype=np.float64,
        ),
        "predictions": np.asarray(
            [float(row["prediction"]) for row in rows],
            dtype=np.float64,
        ),
    }


def _safe_spearman(first, second):
    if len(first) < 2:
        return float("nan")
    return float(spearmanr(first, second)[0])


def _safe_pearson(first, second):
    if (
            len(first) < 2
            or np.std(first) <= 1e-12
            or np.std(second) <= 1e-12):
        return float("nan")
    return float(pearsonr(first, second)[0])


def _metrics(labels, predictions):
    labels = np.asarray(labels, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    residual = predictions - labels
    prediction_std = float(np.std(predictions))
    prediction_min = float(np.min(predictions))
    prediction_max = float(np.max(predictions))
    ground_truth_std = float(np.std(labels))
    return {
        "srcc": _safe_spearman(predictions, labels),
        "mse": float(np.mean(residual ** 2)),
        "mae": float(np.mean(np.abs(residual))),
        "signed_bias": float(np.mean(residual)),
        "prediction_mean": float(np.mean(predictions)),
        "prediction_std": prediction_std,
        "prediction_min": prediction_min,
        "prediction_max": prediction_max,
        "ground_truth_mean": float(np.mean(labels)),
        "ground_truth_std": ground_truth_std,
        "std_ratio": prediction_std / max(ground_truth_std, 1e-12),
        "score_collapse": score_collapsed(
            prediction_std, prediction_min, prediction_max
        ),
    }


def _stable_seed(*parts):
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _state_temporal_shuffle(record, seed, task):
    state = record["fusion_state"].clone()
    valid = torch.nonzero(
        record["valid_mask"][0], as_tuple=False
    ).reshape(-1).cpu().numpy()
    rng = np.random.RandomState(
        _stable_seed("temporal", task, record["sample_id"], seed)
    )
    permutation = valid[rng.permutation(len(valid))]
    state[:, valid] = record["fusion_state"][:, permutation]
    return state


def _cross_video_donors(records, seed, task):
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[int(record["valid_mask"].sum())].append(index)
    donors = {}
    singleton_count = 0
    for valid_length, indices in sorted(groups.items()):
        if len(indices) == 1:
            donors[indices[0]] = indices[0]
            singleton_count += 1
            continue
        rng = np.random.RandomState(
            _stable_seed("cross_video", task, valid_length, seed)
        )
        order = np.asarray(indices)[rng.permutation(len(indices))]
        shifted = np.roll(order, -1)
        donors.update({
            int(receiver): int(donor)
            for receiver, donor in zip(order, shifted)
        })
    return donors, singleton_count, len(groups)


def _attention_sensitivity(full, intervention):
    full = np.asarray(full, dtype=np.float64)
    intervention = np.asarray(intervention, dtype=np.float64)
    midpoint = 0.5 * (full + intervention)
    eps = 1e-12
    js = 0.5 * np.sum(
        full * np.log((full + eps) / (midpoint + eps))
    ) + 0.5 * np.sum(
        intervention * np.log(
            (intervention + eps) / (midpoint + eps)
        )
    )
    k = min(3, len(full))
    full_top = set(np.argsort(full)[-k:].tolist())
    intervention_top = set(np.argsort(intervention)[-k:].tolist())
    return {
        "attention_l1": float(np.sum(np.abs(full - intervention))),
        "attention_js": float(js),
        "top1_agreement": float(np.argmax(full) == np.argmax(intervention)),
        "top3_overlap": float(
            len(full_top.intersection(intervention_top)) / max(k, 1)
        ),
    }


def _sensitivity(
        task, mode, seed, labels, full_predictions, predictions,
        full_residuals, residuals, full_weights, weights):
    metric = _metrics(labels, predictions)
    full_metric = _metrics(labels, full_predictions)
    prediction_difference = predictions - full_predictions
    residual_difference = residuals - full_residuals
    attention = [
        _attention_sensitivity(full, changed)
        for full, changed in zip(full_weights, weights)
    ]
    common = {
        "task": task, "mode": mode,
        "seed": "" if seed is None else int(seed),
    }
    per_task = {
        **common, **metric,
        "delta_srcc_vs_full": metric["srcc"] - full_metric["srcc"],
        "delta_mse_vs_full": metric["mse"] - full_metric["mse"],
    }
    prediction_row = {
        **common,
        "prediction_mae_difference": float(np.mean(
            np.abs(prediction_difference)
        )),
        "prediction_max_absolute_difference": float(np.max(
            np.abs(prediction_difference)
        )),
        "prediction_pearson_vs_full": _safe_pearson(
            full_predictions, predictions
        ),
        "prediction_spearman_vs_full": _safe_spearman(
            full_predictions, predictions
        ),
    }
    residual_row = {
        **common,
        "residual_mean_absolute_change": float(np.mean(
            np.abs(residual_difference)
        )),
        "residual_max_absolute_change": float(np.max(
            np.abs(residual_difference)
        )),
        "residual_pearson_vs_full": _safe_pearson(
            full_residuals, residuals
        ),
        "residual_spearman_vs_full": _safe_spearman(
            full_residuals, residuals
        ),
        "full_residual_std": float(np.std(full_residuals)),
        "intervention_residual_std": float(np.std(residuals)),
    }
    attention_row = {
        **common,
        **{
            name: float(np.mean([row[name] for row in attention]))
            for name in attention[0]
        },
    }
    return per_task, prediction_row, residual_row, attention_row


def _load_task(task, root, device):
    task_root = root / task
    fairness = json.loads(
        (task_root / "fairness_all_modes.json").read_text(encoding="utf-8")
    )
    if not fairness.get("passed", False):
        raise RuntimeError("SCORER_FAIRNESS_FAIL: " + task)
    fusion_root = task_root / "fusion_state"
    checkpoint = fusion_root / "best_validation_collapse_guarded_srcc.pt"
    if not checkpoint.exists():
        raise FileNotFoundError("FSTES checkpoint unavailable: " + str(checkpoint))
    payload = _torch_load(checkpoint)
    if payload.get("task") != task or int(payload.get("seed", -1)) != 0:
        raise ValueError("FSTES checkpoint task/seed mismatch: " + task)
    config = payload.get("config") or {}
    model_config = config.get("model_config")
    dataset_config = dict(config.get("dataset_config") or {})
    if model_config is None or not dataset_config:
        raise ValueError("checkpoint is missing model/dataset configuration")
    if model_config["model_conf"].get("scorer_mode") != "fusion_state":
        raise ValueError("checkpoint is not a fusion_state FSTES model")
    dataset_config["return_valid_mask"] = True
    model = build_model(**model_config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    model.counterfactual_diagnostics = True
    split = {
        "task": task,
        "test_ids": payload["split_ids"]["test_ids"],
    }
    loader = build_clean_test_loader(dataset_config, split)
    trace = json.loads(
        (fusion_root / "fairness_trace.json").read_text(encoding="utf-8")
    )
    test_seed = int(trace["test_gumbel_seed"])
    records = []
    with isolated_rng(test_seed):
        with torch.no_grad():
            for batch in loader:
                model_input, label, metadata, _ = _prepare_batch(
                    batch, device, return_metadata=True,
                    return_rubric=True,
                )
                prediction, info = model(model_input)
                diagnostics = info["scorer_diagnostics"]
                records.append({
                    "sample_id": str(metadata[0]),
                    "label": float(label.detach().cpu().reshape(-1)[0]),
                    "prediction": float(
                        prediction.detach().cpu().reshape(-1)[0]
                    ),
                    "temporal_feature": diagnostics[
                        "counterfactual_temporal_feature"
                    ].detach().cpu(),
                    "fusion_state": diagnostics[
                        "counterfactual_fusion_state"
                    ].detach().cpu(),
                    "valid_mask": diagnostics[
                        "valid_mask"
                    ].detach().cpu(),
                    "local_evidence": diagnostics[
                        "local_evidence"
                    ].detach().cpu(),
                    "global_logit": diagnostics[
                        "global_logit"
                    ].detach().cpu(),
                    "full_residual": float(
                        diagnostics["temporal_residual"].detach().cpu()[0]
                    ),
                    "full_weights": diagnostics[
                        "weights"
                    ].detach().cpu()[0][
                        diagnostics["valid_mask"].detach().cpu()[0]
                    ].numpy(),
                })
    return model, records, payload, trace


def _run_intervention(
        model, records, device, mode,
        state_overrides=None):
    predictions = []
    residuals = []
    weights = []
    with torch.no_grad():
        for index, record in enumerate(records):
            state = (
                record["fusion_state"]
                if state_overrides is None else state_overrides[index]
            )
            final_logit, diagnostics = (
                model.temporal_scorer.counterfactual_from_cache(
                    record["temporal_feature"].to(device),
                    record["valid_mask"].to(device),
                    record["global_logit"].to(device),
                    record["local_evidence"].to(device),
                    state.to(device), mode,
                )
            )
            predictions.append(float(torch.sigmoid(final_logit).cpu()[0]))
            residuals.append(float(
                diagnostics["temporal_residual"].cpu()[0]
            ))
            valid = record["valid_mask"][0].numpy().astype(bool)
            weights.append(
                diagnostics["weights"].cpu().numpy()[0][valid]
            )
    return (
        np.asarray(predictions, dtype=np.float64),
        np.asarray(residuals, dtype=np.float64),
        weights,
    )


def _mean_rows(rows, mode):
    numeric = [
        key for key, value in rows[0].items()
        if key not in ("task", "mode", "seed")
        and isinstance(value, (int, float, np.number, bool))
    ]
    return {
        "task": rows[0]["task"], "mode": mode, "seed": "mean_20",
        **{
            key: float(np.mean([float(row[key]) for row in rows]))
            for key in numeric
        },
    }


def _macro_rows(per_task_rows):
    output = []
    groups = defaultdict(list)
    for row in per_task_rows:
        groups[(row["mode"], row["seed"])].append(row)
    for (mode, seed), rows in groups.items():
        if len(rows) != len(TASKS):
            continue
        output.append({
            "mode": mode, "seed": seed,
            "macro_srcc": float(np.mean([row["srcc"] for row in rows])),
            "macro_mse": float(np.mean([row["mse"] for row in rows])),
            "macro_mae": float(np.mean([row["mae"] for row in rows])),
            "macro_signed_bias": float(np.mean([
                row["signed_bias"] for row in rows
            ])),
            "collapse_count": int(sum(
                bool(row["score_collapse"]) for row in rows
            )),
        })
    for mode in SHUFFLE_MODES:
        selected = [
            row for row in output
            if row["mode"] == mode and isinstance(row["seed"], int)
        ]
        values = np.asarray([row["macro_srcc"] for row in selected])
        if values.size:
            half_width = 1.96 * float(np.std(values, ddof=1)) / math.sqrt(
                len(values)
            )
            output.append({
                "mode": mode, "seed": "mean_20",
                "macro_srcc": float(np.mean(values)),
                "macro_srcc_std": float(np.std(values, ddof=1)),
                "macro_srcc_ci95_low": float(np.mean(values) - half_width),
                "macro_srcc_ci95_high": float(np.mean(values) + half_width),
                "macro_mse": float(np.mean([
                    row["macro_mse"] for row in selected
                ])),
            })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument(
        "--input_root", default="results/scorer_stage_a_seed0"
    )
    parser.add_argument(
        "--output_dir", default="reports/fstes_mechanism"
    )
    parser.add_argument(
        "--fstes_eval_mode", nargs="+", choices=FSTES_EVAL_MODES,
        default=list(FSTES_EVAL_MODES),
    )
    parser.add_argument("--num_permutations", type=int, default=20)
    args = parser.parse_args()
    if args.num_permutations != 20:
        raise ValueError("num_permutations is frozen at 20")
    requested = set(args.fstes_eval_mode)
    required = set(FSTES_EVAL_MODES)
    if requested != required:
        raise ValueError(
            "formal mechanism validation requires all eval modes"
        )
    root = Path(args.input_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_root = output / "raw_counterfactual"
    raw_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda:{}".format(args.gpu)
        if torch.cuda.is_available() else "cpu"
    )

    baseline_rows = []
    per_task_rows = []
    prediction_rows = []
    residual_rows = []
    attention_rows = []
    evidence_rows = []
    branch_rows = []
    shuffle_rows = {mode: [] for mode in SHUFFLE_MODES}
    residual_change_pool = defaultdict(list)
    task_results = {}

    for task in TASKS:
        model, records, payload, trace = _load_task(task, root, device)
        labels = np.asarray([row["label"] for row in records])
        full_predictions = np.asarray([
            row["prediction"] for row in records
        ])
        full_residuals = np.asarray([
            row["full_residual"] for row in records
        ])
        full_weights = [row["full_weights"] for row in records]
        historical = _read_predictions(
            root / task / "fusion_state" / "final_test_predictions.csv"
        )
        ids = [row["sample_id"] for row in records]
        id_match = ids == historical["sample_ids"]
        label_max_difference = float(np.max(np.abs(
            labels - historical["labels"]
        )))
        prediction_max_difference = float(np.max(np.abs(
            full_predictions - historical["predictions"]
        )))
        reproduced = bool(
            id_match and label_max_difference == 0
            and prediction_max_difference == 0
        )
        baseline_rows.append({
            "task": task, "sample_count": len(records),
            "sample_ids_match": id_match,
            "label_max_absolute_difference": label_max_difference,
            "prediction_max_absolute_difference": prediction_max_difference,
            "elementwise_reproduction": reproduced,
            "checkpoint_epoch": int(payload["epoch"]),
            "checkpoint_git_commit": payload.get("git_commit", "unavailable"),
            "evaluation_git_commit": trace.get("git_commit", "unavailable"),
        })
        if not reproduced:
            _write_csv(output / "baseline_reproduction.csv", baseline_rows)
            raise RuntimeError("COUNTERFACTUAL_BASELINE_REPRO_FAIL: " + task)

        full_metric = _metrics(labels, full_predictions)
        per_task_rows.append({
            "task": task, "mode": "full", "seed": "", **full_metric,
            "delta_srcc_vs_full": 0.0, "delta_mse_vs_full": 0.0,
        })
        original = _read_predictions(
            root / task / "original" / "final_test_predictions.csv"
        )
        if (
                ids != original["sample_ids"]
                or not np.array_equal(labels, original["labels"])):
            raise RuntimeError(
                "Original/FSTES test population mismatch: " + task
            )
        original_metric = _metrics(
            original["labels"], original["predictions"]
        )

        task_outputs = {
            "full": {
                "predictions": full_predictions,
                "residuals": full_residuals,
                "weights": full_weights,
                "metric": full_metric,
            },
            "original_metric": original_metric,
        }
        for mode in DIRECT_MODES:
            predictions, residuals, weights = _run_intervention(
                model, records, device, mode
            )
            result = _sensitivity(
                task, mode, None, labels,
                full_predictions, predictions,
                full_residuals, residuals,
                full_weights, weights,
            )
            per_task_rows.append(result[0])
            prediction_rows.append(result[1])
            residual_rows.append(result[2])
            attention_rows.append(result[3])
            residual_change_pool[mode].extend(
                np.abs(residuals - full_residuals).tolist()
            )
            task_outputs[mode] = {
                "predictions": predictions, "residuals": residuals,
                "weights": weights, "metric": result[0],
            }

        temporal_task_rows = []
        cross_task_rows = []
        temporal_weight_stack = []
        cross_weight_stack = []
        temporal_residual_stack = []
        cross_residual_stack = []
        maximum_steps = max(len(value) for value in full_weights)
        for seed in PERMUTATION_SEEDS:
            temporal_states = [
                _state_temporal_shuffle(record, seed, task)
                for record in records
            ]
            predictions, residuals, weights = _run_intervention(
                model, records, device, "temporal_shuffle_state",
                temporal_states,
            )
            result = _sensitivity(
                task, "temporal_shuffle_state", seed, labels,
                full_predictions, predictions,
                full_residuals, residuals,
                full_weights, weights,
            )
            temporal_task_rows.append(result[0])
            shuffle_rows["temporal_shuffle_state"].append({
                **result[0],
                **{
                    key: value for key, value in result[1].items()
                    if key not in ("task", "mode", "seed")
                },
                **{
                    key: value for key, value in result[2].items()
                    if key not in ("task", "mode", "seed")
                },
                **{
                    key: value for key, value in result[3].items()
                    if key not in ("task", "mode", "seed")
                },
            })
            prediction_rows.append(result[1])
            residual_rows.append(result[2])
            attention_rows.append(result[3])
            residual_change_pool["temporal_shuffle_state"].extend(
                np.abs(residuals - full_residuals).tolist()
            )
            temporal_residual_stack.append(residuals)
            padded = np.full((len(weights), maximum_steps), np.nan)
            for index, value in enumerate(weights):
                padded[index, :len(value)] = value
            temporal_weight_stack.append(padded)

            donors, singleton_count, length_group_count = (
                _cross_video_donors(records, seed, task)
            )
            cross_states = []
            for receiver in range(len(records)):
                donor = donors[receiver]
                state = records[donor]["fusion_state"]
                if state.shape != records[receiver]["fusion_state"].shape:
                    raise RuntimeError("SCORER_STATE_ALIGNMENT_FAIL")
                cross_states.append(state)
            predictions, residuals, weights = _run_intervention(
                model, records, device, "cross_video_shuffle_state",
                cross_states,
            )
            result = _sensitivity(
                task, "cross_video_shuffle_state", seed, labels,
                full_predictions, predictions,
                full_residuals, residuals,
                full_weights, weights,
            )
            result[0].update({
                "singleton_video_count": singleton_count,
                "valid_length_group_count": length_group_count,
            })
            cross_task_rows.append(result[0])
            shuffle_rows["cross_video_shuffle_state"].append({
                **result[0],
                **{
                    key: value for key, value in result[1].items()
                    if key not in ("task", "mode", "seed")
                },
                **{
                    key: value for key, value in result[2].items()
                    if key not in ("task", "mode", "seed")
                },
                **{
                    key: value for key, value in result[3].items()
                    if key not in ("task", "mode", "seed")
                },
                "singleton_video_count": singleton_count,
                "valid_length_group_count": length_group_count,
            })
            prediction_rows.append(result[1])
            residual_rows.append(result[2])
            attention_rows.append(result[3])
            residual_change_pool["cross_video_shuffle_state"].extend(
                np.abs(residuals - full_residuals).tolist()
            )
            cross_residual_stack.append(residuals)
            padded = np.full((len(weights), maximum_steps), np.nan)
            for index, value in enumerate(weights):
                padded[index, :len(value)] = value
            cross_weight_stack.append(padded)

        per_task_rows.extend(temporal_task_rows)
        per_task_rows.extend(cross_task_rows)
        per_task_rows.append(_mean_rows(
            temporal_task_rows, "temporal_shuffle_state"
        ))
        per_task_rows.append(_mean_rows(
            cross_task_rows, "cross_video_shuffle_state"
        ))

        for record in records:
            valid = record["valid_mask"][0].numpy().astype(bool)
            evidence = record["local_evidence"].numpy()[0][valid]
            absolute_saturation = float(np.mean(np.abs(evidence) >= 0.99))
            positive_saturation = float(np.mean(evidence >= 0.99))
            evidence_rows.append({
                "grain": "video", "task": task,
                "sample_id": record["sample_id"],
                "evidence_mean": float(np.mean(evidence)),
                "evidence_std": float(np.std(evidence)),
                "evidence_min": float(np.min(evidence)),
                "evidence_max": float(np.max(evidence)),
                "fraction_absolute_ge_0p99": absolute_saturation,
                "fraction_positive_ge_0p99": positive_saturation,
                "evidence_saturation_video": bool(
                    absolute_saturation >= 0.9
                ),
            })
        current_evidence = [
            row for row in evidence_rows
            if row["grain"] == "video" and row["task"] == task
        ]
        evidence_rows.append({
            "grain": "task", "task": task, "sample_id": "ALL",
            "evidence_mean": float(np.mean([
                row["evidence_mean"] for row in current_evidence
            ])),
            "evidence_std": float(np.mean([
                row["evidence_std"] for row in current_evidence
            ])),
            "evidence_min": float(np.min([
                row["evidence_min"] for row in current_evidence
            ])),
            "evidence_max": float(np.max([
                row["evidence_max"] for row in current_evidence
            ])),
            "fraction_absolute_ge_0p99": float(np.mean([
                row["fraction_absolute_ge_0p99"]
                for row in current_evidence
            ])),
            "fraction_positive_ge_0p99": float(np.mean([
                row["fraction_positive_ge_0p99"]
                for row in current_evidence
            ])),
            "saturation_video_percentage": float(np.mean([
                row["evidence_saturation_video"]
                for row in current_evidence
            ])),
        })

        branch_metric = task_outputs["branch_off"]["metric"]
        full_gain = full_metric["srcc"] - original_metric["srcc"]
        branch_gain = branch_metric["srcc"] - original_metric["srcc"]
        branch_rows.append({
            "task": task,
            "original_srcc": original_metric["srcc"],
            "full_srcc": full_metric["srcc"],
            "branch_off_srcc": branch_metric["srcc"],
            "full_gain": full_gain,
            "trained_global_branch_gain": branch_gain,
            "inference_contribution": (
                (full_gain - branch_gain) / (abs(full_gain) + 1e-12)
                if full_gain > 0 else "not_defined_full_gain_nonpositive"
            ),
        })

        full_padded = np.full((len(records), maximum_steps), np.nan)
        evidence_padded = np.full((len(records), maximum_steps), np.nan)
        for index, record in enumerate(records):
            full_padded[index, :len(record["full_weights"])] = (
                record["full_weights"]
            )
            valid = record["valid_mask"][0].numpy().astype(bool)
            value = record["local_evidence"].numpy()[0][valid]
            evidence_padded[index, :len(value)] = value
        np.savez_compressed(
            raw_root / (task + ".npz"),
            sample_ids=np.asarray(ids),
            valid_lengths=np.asarray([
                int(record["valid_mask"].sum()) for record in records
            ]),
            local_evidence=evidence_padded,
            full_attention=full_padded,
            full_residual=full_residuals,
            uniform_attention=np.asarray([
                np.pad(
                    task_outputs["uniform_weight"]["weights"][index],
                    (0, maximum_steps - len(
                        task_outputs["uniform_weight"]["weights"][index]
                    )), constant_values=np.nan,
                ) for index in range(len(records))
            ]),
            zero_state_attention=np.asarray([
                np.pad(
                    task_outputs["zero_fusion_state"]["weights"][index],
                    (0, maximum_steps - len(
                        task_outputs["zero_fusion_state"]["weights"][index]
                    )), constant_values=np.nan,
                ) for index in range(len(records))
            ]),
            temporal_shuffle_attention=np.stack(temporal_weight_stack),
            cross_video_shuffle_attention=np.stack(cross_weight_stack),
            temporal_shuffle_residual=np.stack(temporal_residual_stack),
            cross_video_shuffle_residual=np.stack(cross_residual_stack),
        )
        task_results[task] = task_outputs
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    video_evidence = [row for row in evidence_rows if row["grain"] == "video"]
    evidence_rows.append({
        "grain": "overall", "task": "ALL", "sample_id": "ALL",
        "evidence_mean": float(np.mean([
            row["evidence_mean"] for row in video_evidence
        ])),
        "evidence_std": float(np.mean([
            row["evidence_std"] for row in video_evidence
        ])),
        "evidence_min": float(np.min([
            row["evidence_min"] for row in video_evidence
        ])),
        "evidence_max": float(np.max([
            row["evidence_max"] for row in video_evidence
        ])),
        "fraction_absolute_ge_0p99": float(np.mean([
            row["fraction_absolute_ge_0p99"] for row in video_evidence
        ])),
        "fraction_positive_ge_0p99": float(np.mean([
            row["fraction_positive_ge_0p99"] for row in video_evidence
        ])),
        "saturation_video_percentage": float(np.mean([
            row["evidence_saturation_video"] for row in video_evidence
        ])),
    })

    macro_rows = _macro_rows(per_task_rows)
    for row in macro_rows:
        if row["mode"] in SHUFFLE_MODES and row["seed"] == "mean_20":
            selected = [
                value for value in prediction_rows
                if value["mode"] == row["mode"]
            ]
            row["mean_prediction_mae_difference"] = float(np.mean([
                value["prediction_mae_difference"] for value in selected
            ]))
            row["mean_prediction_max_absolute_difference"] = float(np.mean([
                value["prediction_max_absolute_difference"]
                for value in selected
            ]))
    macro_by = {
        (row["mode"], str(row["seed"])): row for row in macro_rows
    }
    full_macro = macro_by[("full", "")]["macro_srcc"]
    branch_macro = macro_by[("branch_off", "")]["macro_srcc"]
    uniform_macro = macro_by[("uniform_weight", "")]["macro_srcc"]
    zero_macro = macro_by[("zero_fusion_state", "")]["macro_srcc"]

    direct_by_task = {
        (row["task"], row["mode"]): row
        for row in per_task_rows
        if row["seed"] == ""
    }
    gate1 = {
        "macro_delta": full_macro - branch_macro,
        "strict_wins": sum(
            direct_by_task[(task, "full")]["srcc"]
            > direct_by_task[(task, "branch_off")]["srcc"]
            for task in TASKS
        ),
    }
    gate1["passed"] = bool(
        gate1["macro_delta"] >= 0.002 and gate1["strict_wins"] >= 3
    )
    gate2 = {
        "macro_delta": full_macro - uniform_macro,
        "non_decline": sum(
            direct_by_task[(task, "full")]["srcc"]
            >= direct_by_task[(task, "uniform_weight")]["srcc"]
            for task in TASKS
        ),
    }
    gate2["passed"] = bool(
        gate2["macro_delta"] >= 0.001 and gate2["non_decline"] >= 3
    )
    gate3 = {
        "macro_delta": full_macro - zero_macro,
        "strict_wins": sum(
            direct_by_task[(task, "full")]["srcc"]
            > direct_by_task[(task, "zero_fusion_state")]["srcc"]
            for task in TASKS
        ),
    }
    gate3["passed"] = bool(
        gate3["macro_delta"] >= 0.001 and gate3["strict_wins"] >= 3
    )

    shuffle_gate = {}
    for mode in SHUFFLE_MODES:
        rows = shuffle_rows[mode]
        mean_by_task = {
            task: float(np.mean([
                row["srcc"] for row in rows if row["task"] == task
            ])) for task in TASKS
        }
        task_deltas = {
            task: direct_by_task[(task, "full")]["srcc"] - mean_by_task[task]
            for task in TASKS
        }
        shuffle_gate[mode] = {
            "macro_delta": float(np.mean(list(task_deltas.values()))),
            "positive_tasks": int(sum(
                value > 0 for value in task_deltas.values()
            )),
            "per_task_delta": task_deltas,
        }
        shuffle_gate[mode]["passed"] = bool(
            shuffle_gate[mode]["macro_delta"] > 0
            and shuffle_gate[mode]["positive_tasks"] >= 4
        )
    gate4 = {
        **shuffle_gate,
        "passed": bool(all(
            value["passed"] for value in shuffle_gate.values()
        )),
    }
    zero_residual_change = float(np.mean(
        residual_change_pool["zero_fusion_state"]
    ))
    temporal_residual_change = float(np.mean(
        residual_change_pool["temporal_shuffle_state"]
    ))
    gate5 = {
        "zero_state_mean_absolute_change": zero_residual_change,
        "temporal_shuffle_mean_absolute_change": temporal_residual_change,
        "passed": bool(max(
            zero_residual_change, temporal_residual_change
        ) >= 0.005),
    }
    overall_saturation = evidence_rows[-1]["saturation_video_percentage"]
    mechanism_gates = {
        "gate1_temporal_branch": gate1,
        "gate2_learned_weight": gate2,
        "gate3_fusion_state": gate3,
        "gate4_state_alignment": gate4,
        "gate5_residual_sensitivity": gate5,
    }
    failed_codes = []
    if not gate1["passed"]:
        failed_codes.append("FSTES_INFERENCE_BRANCH_UNUSED")
    if not gate2["passed"]:
        failed_codes.append("FSTES_WEIGHTING_UNUSED")
    if not gate3["passed"]:
        failed_codes.append("FUSION_STATE_UNUSED")
    if not gate4["passed"]:
        failed_codes.append("FUSION_STATE_ALIGNMENT_UNUSED")
    if not gate5["passed"]:
        failed_codes.append("FSTES_RESIDUAL_INSENSITIVE")
    collapse_gate_failures = sum(
        not mechanism_gates[name]["passed"]
        for name in (
            "gate2_learned_weight", "gate3_fusion_state",
            "gate4_state_alignment", "gate5_residual_sensitivity",
        )
    )
    evidence_collapse = bool(
        overall_saturation > 0.90 and collapse_gate_failures >= 2
    )
    if evidence_collapse:
        failed_codes.append("FSTES_MECHANISM_FAIL_EVIDENCE_COLLAPSE")
    counterfactual_passed = not failed_codes
    status = (
        "FSTES_COUNTERFACTUAL_GATES_PASS"
        if counterfactual_passed else "FSTES_MECHANISM_REJECTED"
    )
    gate_payload = {
        "status": status,
        "recommend_legacy": False,
        "baseline_reproduction_passed": all(
            row["elementwise_reproduction"] for row in baseline_rows
        ),
        "gates": mechanism_gates,
        "overall_evidence_saturation_video_percentage": overall_saturation,
        "evidence_collapse_rule_triggered": evidence_collapse,
        "failure_codes": failed_codes,
        "next_step": (
            "GLOBAL_RESIDUAL_CONTROL_REQUIRED"
            if counterfactual_passed else "STOP_FSTES_PERMANENTLY"
        ),
    }

    original_macro = float(np.mean([
        task_results[task]["original_metric"]["srcc"] for task in TASKS
    ]))
    full_gain_macro = full_macro - original_macro
    branch_gain_macro = branch_macro - original_macro
    branch_rows.append({
        "task": "ArithmeticMacro",
        "original_srcc": original_macro,
        "full_srcc": full_macro,
        "branch_off_srcc": branch_macro,
        "full_gain": full_gain_macro,
        "trained_global_branch_gain": branch_gain_macro,
        "inference_contribution": (
            (full_gain_macro - branch_gain_macro)
            / (abs(full_gain_macro) + 1e-12)
            if full_gain_macro > 0 else "not_defined_full_gain_nonpositive"
        ),
    })

    attention_by_mode = {}
    for mode in (
            "zero_fusion_state", "temporal_shuffle_state",
            "cross_video_shuffle_state"):
        selected = [row for row in attention_rows if row["mode"] == mode]
        attention_by_mode[mode] = {
            "mean_l1": float(np.mean([
                row["attention_l1"] for row in selected
            ])),
            "mean_js": float(np.mean([
                row["attention_js"] for row in selected
            ])),
        }

    _write_csv(output / "baseline_reproduction.csv", baseline_rows)
    _write_csv(output / "counterfactual_per_task.csv", per_task_rows)
    _write_csv(output / "counterfactual_macro.csv", macro_rows)
    _write_csv(
        output / "temporal_shuffle_distribution.csv",
        shuffle_rows["temporal_shuffle_state"],
    )
    _write_csv(
        output / "cross_video_shuffle_distribution.csv",
        shuffle_rows["cross_video_shuffle_state"],
    )
    _write_csv(output / "prediction_sensitivity.csv", prediction_rows)
    _write_csv(output / "residual_sensitivity.csv", residual_rows)
    _write_csv(output / "attention_sensitivity.csv", attention_rows)
    _write_csv(output / "evidence_saturation.csv", evidence_rows)
    _write_csv(output / "branch_off_analysis.csv", branch_rows)
    _write_json(output / "mechanism_gate.json", gate_payload)

    report_lines = [
        "# FSTES mechanism counterfactual validation", "",
        "Status: `{}`".format(status),
        "RECOMMEND_LEGACY = `{}`".format(
            str(gate_payload["recommend_legacy"]).lower()
        ), "",
        "1. Full FSTES historical prediction reproduction: `{}`; maximum prediction difference = {:.12g}.".format(
            gate_payload["baseline_reproduction_passed"],
            max(row["prediction_max_absolute_difference"] for row in baseline_rows),
        ),
        "2. Branch-off: full macro={:.6f}, branch-off macro={:.6f}, delta={:+.6f}; Gate 1 `{}`.".format(
            full_macro, branch_macro, gate1["macro_delta"], gate1["passed"]
        ),
        "3. Trained-global contribution: full gain={:+.6f}, branch-off gain={:+.6f}, inference contribution ratio={}.".format(
            full_gain_macro, branch_gain_macro,
            branch_rows[-1]["inference_contribution"],
        ),
        "4. Uniform weight: macro={:.6f}, full-uniform={:+.6f}; Gate 2 `{}`.".format(
            uniform_macro, gate2["macro_delta"], gate2["passed"]
        ),
        "5. Zero Fusion State: macro={:.6f}, full-zero={:+.6f}; Gate 3 `{}`.".format(
            zero_macro, gate3["macro_delta"], gate3["passed"]
        ),
        "6. Temporal shuffle: macro delta={:+.6f}, positive tasks={}/6; Cross-video shuffle: macro delta={:+.6f}, positive tasks={}/6; Gate 4 `{}`.".format(
            shuffle_gate["temporal_shuffle_state"]["macro_delta"],
            shuffle_gate["temporal_shuffle_state"]["positive_tasks"],
            shuffle_gate["cross_video_shuffle_state"]["macro_delta"],
            shuffle_gate["cross_video_shuffle_state"]["positive_tasks"],
            gate4["passed"],
        ),
        "7. Overall residual mean absolute change: zero-state={:.8f}, temporal-shuffle={:.8f}; Gate 5 `{}`.".format(
            zero_residual_change, temporal_residual_change, gate5["passed"]
        ),
        "8. Attention/residual mechanism: zero-state mean attention L1={:.8f}, residual change={:.8f}; temporal-shuffle attention L1={:.8f}, residual change={:.8f}; cross-video attention L1={:.8f}.".format(
            attention_by_mode["zero_fusion_state"]["mean_l1"],
            zero_residual_change,
            attention_by_mode["temporal_shuffle_state"]["mean_l1"],
            temporal_residual_change,
            attention_by_mode["cross_video_shuffle_state"]["mean_l1"],
        ),
        "9. Evidence saturation-video percentage={:.2%}; collapse rule `{}`.".format(
            overall_saturation, evidence_collapse
        ),
        "10. Current-video/current-time Fusion State dependence: `{}`.".format(
            "supported" if gate3["passed"] and gate4["passed"] else "not supported"
        ),
        "11. Global Residual Control: `{}`.".format(
            "required next; not implemented or trained yet"
            if counterfactual_passed else "forbidden because a core gate failed"
        ),
        "12. The paper claim `Fusion-State-Aware Temporal Evidence Scoring` is `{}` at this stage.".format(
            "not yet validated" if counterfactual_passed else "rejected"
        ), "",
        "Failure codes: `{}`".format(failed_codes), "",
        "```json", json.dumps(_json_ready(gate_payload), indent=2), "```", "",
    ]
    (output / "mechanism_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(status)
    print("RECOMMEND_LEGACY=false")


if __name__ == "__main__":
    main()
