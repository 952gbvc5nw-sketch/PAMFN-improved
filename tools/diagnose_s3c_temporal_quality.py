#!/usr/bin/env python3
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import AQADataset, get_train_quality_thresholds
from models.pamfn import PAMFN


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
AUDIT_SEED = 20260826
NUMERICAL_ATOL = 1e-5
NUMERICAL_NORMWISE_RTOL = 1e-6


def write_csv(path, rows):
    rows = list(rows)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_spearman(left, right):
    value, _ = spearmanr(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    return float(value) if np.isfinite(value) else float("nan")


def numerical_equivalence_metrics(value, target, dim):
    """Report strict and FP32-ULP-aware temporal mean equivalence."""
    actual = value.mean(dim=dim)
    difference = (actual - target).abs()
    error = float(difference.max().detach().cpu())
    target_numpy = target.detach().cpu().numpy().astype(
        np.float32, copy=False
    )
    difference_numpy = difference.detach().cpu().numpy().astype(
        np.float64, copy=False
    )
    ulp = np.abs(np.spacing(target_numpy)).astype(
        np.float64, copy=False
    )
    allowed = np.maximum(1e-5, 2.0 * ulp)
    denominator = np.maximum(
        ulp, np.finfo(np.float32).tiny
    )
    fp64_error = float((
        value.double().mean(dim=dim) - target.double()
    ).abs().max().detach().cpu())
    reference_max = float(np.max(np.abs(target_numpy)))
    normwise_limit = (
        NUMERICAL_ATOL
        + NUMERICAL_NORMWISE_RTOL * reference_max
    )
    return {
        "strict_pass": bool(np.all(
            difference_numpy <= NUMERICAL_ATOL
        )),
        "ulp_aware_pass": bool(np.all(difference_numpy <= allowed)),
        "normwise_pass": bool(error <= normwise_limit),
        "max_absolute_error": error,
        "max_relative_error": float(
            error / max(reference_max, 1e-12)
        ),
        "reference_max_absolute": reference_max,
        "normwise_error_limit": normwise_limit,
        "max_fp32_ulp": float(np.max(ulp)),
        "max_error_over_ulp": float(np.max(
            difference_numpy / denominator
        )),
        "fp64_diagnostic_error": fp64_error,
    }


def summarize_numerical_metrics(metrics, prefix):
    return {
        f"{prefix}_strict_pass": all(
            row["strict_pass"] for row in metrics
        ),
        f"{prefix}_ulp_aware_pass": all(
            row["ulp_aware_pass"] for row in metrics
        ),
        f"{prefix}_normwise_pass": all(
            row["normwise_pass"] for row in metrics
        ),
        f"{prefix}_max_absolute_error": max(
            row["max_absolute_error"] for row in metrics
        ),
        f"{prefix}_max_relative_error": max(
            row["max_relative_error"] for row in metrics
        ),
        f"{prefix}_reference_max_absolute": max(
            row["reference_max_absolute"] for row in metrics
        ),
        f"{prefix}_normwise_error_limit": max(
            row["normwise_error_limit"] for row in metrics
        ),
        f"{prefix}_max_fp32_ulp": max(
            row["max_fp32_ulp"] for row in metrics
        ),
        f"{prefix}_max_error_over_ulp": max(
            row["max_error_over_ulp"] for row in metrics
        ),
        f"{prefix}_fp64_diagnostic_error": max(
            row["fp64_diagnostic_error"] for row in metrics
        ),
    }


def load_state_dict(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, torch.nn.Module):
        return value.state_dict()
    if isinstance(value, dict) and "state_dict" in value:
        return value["state_dict"]
    return value


def load_task_config(task):
    if task in ("Ball", "Clubs", "Hoop", "Ribbon"):
        import configs.RG_feats2 as config
    else:
        import configs.FISV_feats2 as config
    return config


def build_ordered_model(task):
    config = load_task_config(task)
    current = config.multi_modality
    return PAMFN(
        model_dim=current["model_dim"],
        fc_drop=current["fc_drop"],
        fc_r=current["fc_r"],
        feat_drop=current["feat_drop"],
        K=current["K"],
        ms_heads=current["ms_heads"],
        cm_heads=current["cm_heads"],
        ckpt_dir=current["ckpt_dir"],
        rgb_ckpt_name=current["rgb_ckpt_name"],
        flow_ckpt_name=current["flow_ckpt_name"],
        audio_ckpt_name=current["audio_ckpt_name"],
        dataset_name=task,
        ordinal_prototype_weight=1e-4,
        ordinal_quality_thresholds=get_train_quality_thresholds(task, 4),
        ordinal_num_grades=4,
        ordinal_prototype_dim=128,
        ordinal_prototype_temperature=0.1,
        ordinal_prototype_order_margin=0.1,
        ordinal_prototype_order_scale=0.1,
    )


def build_train_loader(task, feat_dir):
    config = load_task_config(task)
    current = config.multi_modality
    dataset = AQADataset(
        dataset_name=task,
        feat_dir=feat_dir,
        rgb_feat=config.features["V"],
        flow_feat=config.features["F"],
        audio_feat=config.features["A"],
        squeeze_rgb_feat="mean",
        is_train=True,
        return_temporal_metadata=True,
    )
    return DataLoader(
        dataset,
        batch_size=current["batch_size"],
        shuffle=False,
        pin_memory=False,
        num_workers=0,
    )


def reset_audit_rng():
    np.random.seed(AUDIT_SEED)
    torch.manual_seed(AUDIT_SEED)
    torch.cuda.manual_seed_all(AUDIT_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def audit_run(entry, feat_dir, device):
    task = entry["task"]
    seed = int(entry["seed"])
    checkpoint = Path(entry["checkpoint"])
    if not checkpoint.is_file():
        return ({
            "task": task,
            "seed": seed,
            "checkpoint": str(checkpoint),
            "status": "checkpoint_unavailable",
        }, [])

    reset_audit_rng()
    model = build_ordered_model(task)
    model.load_state_dict(load_state_dict(checkpoint), strict=True)
    model.to(device).eval()
    loader = build_train_loader(task, feat_dir)

    prototypes = F.normalize(model.quality_prototypes.detach(), dim=1)
    axis = F.normalize(model.quality_axis.detach(), dim=0)
    prototype_positions = prototypes @ axis
    gaps = prototype_positions[1:] - prototype_positions[:-1]
    span = float(
        (prototype_positions[-1] - prototype_positions[0]).cpu()
    )
    center = (prototype_positions[0] + prototype_positions[-1]) / 2
    radius = torch.clamp(
        (prototype_positions[-1] - prototype_positions[0]) / 2,
        min=1e-3,
    )

    source_errors = []
    projector_errors = []
    raw_projector_errors = []
    cross_errors = []
    raw_cross_errors = []
    padding_ratios = []
    valid_cosines = []
    q_stds = []
    q_means = []
    q_maxes = []
    q_mins = []
    labels = []
    metadata_rows = []
    numerical_metrics = {
        "source": [],
        "cross": [],
        "projector": [],
    }

    with torch.no_grad():
        for batch in loader:
            video, audio, flow, label, metadata = batch
            model_input = {
                "V": video.to(device),
                "F": flow.to(device),
                "A": audio.to(device),
            }
            _, info = model(
                model_input,
                temporal_metadata=metadata,
                return_temporal_quality_source=True,
                enforce_decomposition_tolerance=False,
            )
            mask = info["stage2_valid_mask"]
            source = info["stage3_temporal_source"]
            global_source = info["stage3_global_source"]
            local_embedding = info["local_quality_embedding"]
            cross_dim = global_source.shape[1] // 3
            numerical_metrics["source"].append(
                numerical_equivalence_metrics(
                    source, global_source, dim=1
                )
            )
            numerical_metrics["cross"].append(
                numerical_equivalence_metrics(
                    source[:, :, -cross_dim:],
                    global_source[:, -cross_dim:],
                    dim=1,
                )
            )
            numerical_metrics["projector"].append(
                numerical_equivalence_metrics(
                    info["local_quality_pre_norm"],
                    info["global_quality_pre_norm"],
                    dim=1,
                )
            )
            q = torch.tanh(
                (local_embedding @ axis - center) / radius
            )
            count = mask.sum(dim=1).clamp_min(1)
            q_mean = (q * mask).sum(dim=1) / count
            q_variance = (
                (q - q_mean.unsqueeze(1)).pow(2) * mask
            ).sum(dim=1) / count
            q_std = q_variance.sqrt()
            q_max = q.masked_fill(
                ~mask, float("-inf")
            ).max(dim=1).values
            q_min = q.masked_fill(
                ~mask, float("inf")
            ).min(dim=1).values
            valid_source = (
                source * mask.unsqueeze(2)
            ).sum(dim=1) / count.unsqueeze(1)
            cosine = F.cosine_similarity(
                valid_source, global_source, dim=1
            )
            padding = 1.0 - count.float() / mask.shape[1]

            batch_size = label.shape[0]
            source_errors.extend([
                float(info["source_reconstruction_max_error"].cpu())
            ] * batch_size)
            cross_errors.extend([
                float(info["cross_reconstruction_max_error"].cpu())
            ] * batch_size)
            raw_cross_errors.extend([
                float(info[
                    "raw_cross_reconstruction_max_error"
                ].cpu())
            ] * batch_size)
            projector_errors.extend([
                float(
                    info["projector_reconstruction_max_error"].cpu()
                )
            ] * batch_size)
            raw_projector_errors.extend([
                float(info[
                    "raw_projector_reconstruction_max_error"
                ].cpu())
            ] * batch_size)
            padding_ratios.extend(padding.cpu().tolist())
            valid_cosines.extend(cosine.cpu().tolist())
            q_stds.extend(q_std.cpu().tolist())
            q_means.extend(q_mean.cpu().tolist())
            q_maxes.extend(q_max.cpu().tolist())
            q_mins.extend(q_min.cpu().tolist())
            labels.extend(label.reshape(-1).cpu().tolist())
            sample_ids = list(metadata["sample_id"])
            valid_lengths = metadata["valid_length"].reshape(-1).tolist()
            input_lengths = metadata["input_length"].reshape(-1).tolist()
            stage2_lengths = count.cpu().tolist()
            for index, sample_id in enumerate(sample_ids):
                metadata_rows.append({
                    "task": task,
                    "seed": seed,
                    "sample_id": sample_id,
                    "input_valid_length": int(valid_lengths[index]),
                    "input_length": int(input_lengths[index]),
                    "stage2_valid_length": int(stage2_lengths[index]),
                    "stage2_length": int(mask.shape[1]),
                    "padding_ratio": float(padding[index].cpu()),
                })

    row = {
        "task": task,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "status": "complete",
        "sample_count": len(labels),
        "source_reconstruction_max_error": max(source_errors),
        "cross_reconstruction_max_error": max(cross_errors),
        "raw_cross_reconstruction_max_error": max(
            raw_cross_errors
        ),
        "projector_reconstruction_max_error": max(projector_errors),
        "raw_projector_reconstruction_max_error": max(
            raw_projector_errors
        ),
        "padding_ratio": float(np.mean(padding_ratios)),
        "valid_only_pooled_source_global_cosine": float(
            np.mean(valid_cosines)
        ),
        "within_video_q_std_mean": float(np.mean(q_stds)),
        "within_video_q_std_median": float(np.median(q_stds)),
        "fraction_q_std_gt_0p001": float(
            np.mean(np.asarray(q_stds) > 0.001)
        ),
        "fraction_q_std_gt_0p01": float(
            np.mean(np.asarray(q_stds) > 0.01)
        ),
        "masked_mean_q_label_spearman": safe_spearman(q_means, labels),
        "masked_max_q_label_spearman": safe_spearman(q_maxes, labels),
        "masked_min_q_label_spearman": safe_spearman(q_mins, labels),
        "prototype_span": span,
        "order_violation": int((gaps <= 0).sum().cpu()),
        "margin_violation": int(
            (gaps < model.ordinal_prototype_order_margin).sum().cpu()
        ),
    }
    for prefix, metrics in numerical_metrics.items():
        row.update(summarize_numerical_metrics(metrics, prefix))
    return row, metadata_rows


def mean_finite(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def json_number(value):
    return float(value) if np.isfinite(value) else None


def aggregate_tasks(run_rows):
    completed = [row for row in run_rows if row["status"] == "complete"]
    result = []
    metrics = [
        "source_reconstruction_max_error",
        "raw_cross_reconstruction_max_error",
        "projector_reconstruction_max_error",
        "raw_projector_reconstruction_max_error",
        "padding_ratio",
        "valid_only_pooled_source_global_cosine",
        "within_video_q_std_mean",
        "within_video_q_std_median",
        "fraction_q_std_gt_0p001",
        "fraction_q_std_gt_0p01",
        "masked_mean_q_label_spearman",
        "masked_max_q_label_spearman",
        "masked_min_q_label_spearman",
        "prototype_span",
        "source_max_absolute_error",
        "source_max_relative_error",
        "source_normwise_error_limit",
        "source_max_fp32_ulp",
        "source_max_error_over_ulp",
        "source_fp64_diagnostic_error",
        "cross_max_absolute_error",
        "cross_max_relative_error",
        "cross_normwise_error_limit",
        "cross_max_fp32_ulp",
        "cross_max_error_over_ulp",
        "cross_fp64_diagnostic_error",
        "projector_max_absolute_error",
        "projector_max_relative_error",
        "projector_normwise_error_limit",
        "projector_max_fp32_ulp",
        "projector_max_error_over_ulp",
        "projector_fp64_diagnostic_error",
    ]
    for task in ACTIONS:
        rows = [row for row in completed if row["task"] == task]
        output = {
            "task": task,
            "completed_seeds": len(rows),
        }
        for metric in metrics:
            output[metric] = mean_finite([
                row[metric] for row in rows
            ])
        result.append(output)
    return result


def evaluate_gate(run_rows, task_rows):
    complete = [row for row in run_rows if row["status"] == "complete"]
    missing = [
        row for row in run_rows
        if row["status"] == "checkpoint_unavailable"
    ]
    errors = [
        row for row in run_rows
        if row["status"] == "diagnostic_error"
    ]
    diagnostic_complete = len(complete) == 18
    strict_numeric = (
        len(complete) == 18
        and all(
            row["source_strict_pass"]
            and row["cross_strict_pass"]
            and row["projector_strict_pass"]
            for row in complete
        )
    )
    ulp_numeric = (
        len(complete) == 18
        and all(
            row["source_ulp_aware_pass"]
            and row["cross_ulp_aware_pass"]
            and row["projector_ulp_aware_pass"]
            for row in complete
        )
    )
    numeric = (
        len(complete) == 18
        and all(
            row["source_normwise_pass"]
            and row["cross_normwise_pass"]
            and row["projector_normwise_pass"]
            for row in complete
        )
    )
    task_cosines = [
        row["valid_only_pooled_source_global_cosine"]
        for row in task_rows
    ]
    valid_position = (
        all(np.isfinite(task_cosines))
        and all(value >= 0.85 for value in task_cosines)
        and float(np.mean(task_cosines)) >= 0.90
    )
    q_std_means = [row["within_video_q_std_mean"] for row in complete]
    variation = (
        len(q_std_means) == 18
        and float(np.mean(q_std_means)) >= 0.02
        and sum(value >= 0.01 for value in q_std_means) >= 12
        and mean_finite([
            row["fraction_q_std_gt_0p001"] for row in complete
        ]) >= 0.80
    )
    task_correlations = [
        row["masked_mean_q_label_spearman"] for row in task_rows
    ]
    label_relation = (
        all(np.isfinite(task_correlations))
        and float(np.mean(task_correlations)) >= 0.20
        and sum(value > 0 for value in task_correlations) >= 4
    )
    axis = (
        len(complete) == 18
        and all(
            np.isfinite(row["prototype_span"])
            and row["prototype_span"] > 0
            for row in complete
        )
    )
    passed = (
        diagnostic_complete
        and numeric
        and valid_position
        and variation
        and label_relation
        and axis
    )
    if not diagnostic_complete:
        decision = "S3C_SOURCE_DIAGNOSTIC_INCOMPLETE"
        oq_stcm_status = "FIX_DIAGNOSTIC_AND_RERUN"
    elif passed:
        decision = "S3C_TEMPORAL_QUALITY_SOURCE_PASS"
        oq_stcm_status = "SOURCE_GATE_PASS_IMPLEMENT_CUE_NEXT"
    else:
        decision = "S3C_TEMPORAL_QUALITY_SOURCE_FAIL"
        oq_stcm_status = "OQ_STCM_FINAL_STOP"
    return {
        "decision": decision,
        "oq_stcm_status": oq_stcm_status,
        "passed": passed,
        "complete_runs": len(complete),
        "missing_checkpoints": [row["checkpoint"] for row in missing],
        "diagnostic_errors": [{
            "task": row["task"],
            "seed": row["seed"],
            "error": row.get("error", "unknown"),
        } for row in errors],
        "gates": {
            "numerical_consistency": numeric,
            "strict_absolute_consistency_diagnostic": strict_numeric,
            "ulp_aware_consistency_diagnostic": ulp_numeric,
            "valid_position_consistency": valid_position,
            "local_variation": variation,
            "label_relation": label_relation,
            "prototype_axis": axis,
        },
        "observed": {
            "numerical_protocol": (
                "max_abs_error <= 1e-5 + "
                "1e-6*max_abs(reference)"
            ),
            "strict_consistent_runs": sum(
                row["source_strict_pass"]
                and row["cross_strict_pass"]
                and row["projector_strict_pass"]
                for row in complete
            ),
            "ulp_aware_consistent_runs": sum(
                row["source_ulp_aware_pass"]
                and row["cross_ulp_aware_pass"]
                and row["projector_ulp_aware_pass"]
                for row in complete
            ),
            "normwise_consistent_runs": sum(
                row["source_normwise_pass"]
                and row["cross_normwise_pass"]
                and row["projector_normwise_pass"]
                for row in complete
            ),
            "macro_valid_cosine": json_number(
                mean_finite(task_cosines)
            ),
            "overall_mean_q_std": json_number(
                mean_finite(q_std_means)
            ),
            "runs_q_std_ge_0p01": sum(
                value >= 0.01 for value in q_std_means
            ),
            "overall_fraction_q_std_gt_0p001": json_number(
                mean_finite([
                    row["fraction_q_std_gt_0p001"]
                    for row in complete
                ])
            ),
            "macro_masked_mean_q_label_spearman": json_number(
                mean_finite(task_correlations)
            ),
            "positive_tasks": sum(
                value > 0 for value in task_correlations
                if np.isfinite(value)
            ),
        },
    }


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unavailable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = yaml.safe_load(
        Path(args.manifest).read_text(encoding="utf-8")
    )
    entries = [
        entry for entry in manifest["experiments"]
        if entry.get("method") == "ordered"
    ]
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    run_rows = []
    metadata_rows = []
    for entry in entries:
        print(
            "S3C source diagnostic: "
            f"task={entry['task']} seed={entry['seed']}"
        )
        try:
            row, metadata = audit_run(
                entry, args.feat_dir, device
            )
        except Exception as error:
            row = {
                "task": entry["task"],
                "seed": int(entry["seed"]),
                "checkpoint": entry["checkpoint"],
                "status": "diagnostic_error",
                "error": f"{type(error).__name__}: {error}",
            }
            metadata = []
        run_rows.append(row)
        metadata_rows.extend(metadata)
        print(
            f"  status={row['status']} "
            f"q_std={row.get('within_video_q_std_mean', float('nan')):.6f} "
            f"error={row.get('error', '-') }"
        )

    task_rows = aggregate_tasks(run_rows)
    gate = evaluate_gate(run_rows, task_rows)
    gate.update({
        "audit_seed": AUDIT_SEED,
        "numerical_protocol_version": "fp32_normwise_v2",
        "strict_absolute_tolerance": NUMERICAL_ATOL,
        "normwise_relative_tolerance": NUMERICAL_NORMWISE_RTOL,
        "ulp_multiplier": 2.0,
        "manifest": str(args.manifest),
        "git_commit": git_commit(),
    })
    write_csv(output / "source_diagnostic_per_run.csv", run_rows)
    write_csv(output / "source_diagnostic_per_task.csv", task_rows)
    write_csv(output / "dataset_metadata_audit.csv", metadata_rows)
    (output / "source_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# S3C-TQD Source Gate",
        "",
        f"```text\n{gate['decision']}\n{gate['oq_stcm_status']}\n```",
        "",
        f"- 完成 checkpoint：{gate['complete_runs']}/18",
    ]
    for name, value in gate["gates"].items():
        lines.append(f"- {name}: {'PASS' if value else 'FAIL'}")
    (output / "source_decision.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(gate["decision"])
    print(gate["oq_stcm_status"])


if __name__ == "__main__":
    main()
