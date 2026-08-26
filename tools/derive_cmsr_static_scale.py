#!/usr/bin/env python3
"""Freeze the Static-Matched CMSR scale from seed-0 Norm-Cap logs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
CAP = 0.5
LAMBDA_REC = 0.1
EPSILON = 1e-12


def cap_scale(score_norm, weighted_recovery_norm):
    score_norm = float(score_norm)
    weighted_recovery_norm = float(weighted_recovery_norm)
    if weighted_recovery_norm <= CAP * score_norm:
        return 1.0
    if score_norm < EPSILON:
        return 0.0
    return min(
        1.0, CAP * score_norm / (weighted_recovery_norm + EPSILON)
    )


def median_of_task_medians(task_values):
    if set(task_values) != set(TASKS):
        raise ValueError("static scale requires all six tasks exactly once")
    return float(np.median([task_values[task] for task in TASKS]))


def source_hash(files, root):
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def read_task(root, task):
    directory = root / "norm_cap" / task / "gradient_epochs"
    compact = root / "norm_cap" / task / "cap_scale_trace.csv"
    files = [compact] if compact.exists() else sorted(
        directory.glob("batch_*.csv")
    )
    if not files:
        raise FileNotFoundError(
            "seed0 Norm-Cap cap trace not found: {} or {}".format(
                compact, directory
            )
        )
    scales = []
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("mode") not in (None, "", "norm_cap"):
                    raise ValueError("non-Norm-Cap source row: " + str(path))
                if "cap_scale" in row:
                    scales.append(float(row["cap_scale"]))
                else:
                    scales.append(cap_scale(
                        row["score_grad_norm"],
                        row["raw_weighted_recovery_grad_norm"],
                    ))
    if not scales:
        raise ValueError("empty Norm-Cap source rows: " + task)
    values = np.asarray(scales, dtype=np.float64)
    return {
        "task": task,
        "batch_count": int(values.size),
        "scale_mean": float(values.mean()),
        "scale_median": float(np.median(values)),
        "scale_q25": float(np.quantile(values, 0.25)),
        "scale_q75": float(np.quantile(values, 0.75)),
        "cap_trigger_rate": float(np.mean(values < 1.0 - 1e-12)),
        "source_format": (
            "compact_exact_batch_cap_scale"
            if compact.exists() else "full_batch_gradient_logs"
        ),
        "source_log_hash": source_hash(files, root),
    }, files


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed0_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.seed0_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    all_files = []
    for task in TASKS:
        row, files = read_task(root, task)
        rows.append(row)
        all_files.extend(files)
    static_scale = median_of_task_medians({
        row["task"]: row["scale_median"] for row in rows
    })
    payload = {
        "source_seed": 0,
        "source_mode": "norm_cap_exact_batch_trace",
        "cap": CAP,
        "lambda_rec": LAMBDA_REC,
        "aggregation": "median_of_six_per_task_medians",
        "static_scale": static_scale,
        "equivalent_lambda_static": LAMBDA_REC * static_scale,
        "source_log_hash": source_hash(all_files, root),
        "per_task": rows,
    }
    write_csv(output / "static_scale_derivation.csv", rows)
    (output / "static_scale.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# CMSR Static-Matched frozen scale",
        "",
        "- Source: seed0 Norm-Cap exact per-batch cap-scale trace",
        "- Aggregation: median of six per-task medians",
        "- `c_static = {:.12g}`".format(static_scale),
        "- `lambda_static = {:.12g}`".format(LAMBDA_REC * static_scale),
        "- Source log hash: `{}`".format(payload["source_log_hash"]),
        "",
        "This value is frozen before seed1 and must not be recomputed from "
        "seed1/seed2.",
    ]
    (output / "static_scale_decision.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (output / "efficiency_changes.md").write_text(
        "# Norm-Cap multi-seed efficiency changes\n\n"
        "- Per-batch module cosine/HarmRatio/parameter CSVs are disabled "
        "only when `--cmsr_lightweight_logging` is explicit.\n"
        "- Score/recovery loss, gradient norms, cap scale, effective lambda, "
        "and cap trigger remain aggregated once per epoch.\n"
        "- Recovery audits run at 25/50/75/100% and post-hoc Best Coef.\n"
        "- Resume checkpoints are written every 10 epochs (Ribbon: 5) and "
        "at final epoch.\n"
        "- Training gradients, optimizer, scheduler, Legacy test cadence, "
        "and frozen CMSR configuration are unchanged.\n",
        encoding="utf-8",
    )
    print("CMSR_STATIC_SCALE={:.12g}".format(static_scale))
    print("CMSR_STATIC_LAMBDA={:.12g}".format(LAMBDA_REC * static_scale))


if __name__ == "__main__":
    main()
