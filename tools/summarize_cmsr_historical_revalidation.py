#!/usr/bin/env python3
"""Summarize paired Base / historical dynamic Norm-Cap experiments."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fisher_mean_percent(values):
    values = np.asarray(values, dtype=np.float64) / 100.0
    values = np.clip(values, -0.999999, 0.999999)
    return float(np.tanh(np.arctanh(values).mean()) * 100.0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def method_row(seed, task, method, payload):
    same = payload["same_checkpoint"]
    return {
        "seed": seed,
        "task": task,
        "method": method,
        "best_coef": float(payload["best_coef"]),
        "best_avg_coef": float(payload["best_avg_coef"]),
        "mse_at_best_coef": float(same["mse"]),
        "mae_at_best_coef": float(same["mae"]),
        "prediction_std": float(same["prediction_std"]),
        "ground_truth_std": float(same["ground_truth_std"]),
        "score_collapse": bool(same["score_collapse"]),
    }


def summarize(root, output, seeds, reference_path):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference = read_json(reference_path)
    rows = []
    paired = []
    missing = []
    for seed in seeds:
        for task in TASKS:
            task_root = root / "seed{}".format(seed) / task
            paths = {
                "base": task_root / "base" / "stage_a_result.json",
                "norm_cap": task_root / "norm_cap" / "stage_c_result.json",
            }
            if any(not path.is_file() for path in paths.values()):
                missing.append({
                    "seed": seed,
                    "task": task,
                    "missing": [
                        str(path) for path in paths.values() if not path.is_file()
                    ],
                })
                continue
            payloads = {name: read_json(path) for name, path in paths.items()}
            for method, payload in payloads.items():
                if payload.get("task") != task or int(payload.get("seed", -1)) != seed:
                    raise RuntimeError(
                        "CMSR_HISTORICAL_RESULT_IDENTITY_MISMATCH: {}/{}"
                        .format(task, method)
                    )
                rows.append(method_row(seed, task, method, payload))
            base = payloads["base"]
            norm = payloads["norm_cap"]
            base_same = base["same_checkpoint"]
            norm_same = norm["same_checkpoint"]
            pair = {
                "seed": seed,
                "task": task,
                "base_best_coef": float(base["best_coef"]),
                "norm_cap_best_coef": float(norm["best_coef"]),
                "best_coef_delta": float(norm["best_coef"] - base["best_coef"]),
                "base_best_avg_coef": float(base["best_avg_coef"]),
                "norm_cap_best_avg_coef": float(norm["best_avg_coef"]),
                "best_avg_delta": float(
                    norm["best_avg_coef"] - base["best_avg_coef"]
                ),
                "base_mse": float(base_same["mse"]),
                "norm_cap_mse": float(norm_same["mse"]),
                "mse_relative_change": float(
                    (norm_same["mse"] - base_same["mse"])
                    / max(abs(base_same["mse"]), 1e-12)
                ),
                "base_score_collapse": bool(base_same["score_collapse"]),
                "norm_cap_score_collapse": bool(norm_same["score_collapse"]),
            }
            if seed == 0:
                historical = reference["results"][task]
                pair.update({
                    "historical_base_best_coef": historical["base_best_coef"],
                    "historical_norm_cap_best_coef": historical[
                        "norm_cap_best_coef"
                    ],
                    "base_vs_historical_abs_diff": abs(
                        pair["base_best_coef"] - historical["base_best_coef"]
                    ),
                    "norm_cap_vs_historical_abs_diff": abs(
                        pair["norm_cap_best_coef"]
                        - historical["norm_cap_best_coef"]
                    ),
                })
            paired.append(pair)

    write_csv(output / "per_run.csv", rows)
    write_csv(output / "paired_by_task_seed.csv", paired)
    seed_rows = []
    for seed in seeds:
        current = [row for row in paired if row["seed"] == seed]
        if len(current) != len(TASKS):
            continue
        base = [row["base_best_coef"] for row in current]
        norm = [row["norm_cap_best_coef"] for row in current]
        base_avg = [row["base_best_avg_coef"] for row in current]
        norm_avg = [row["norm_cap_best_avg_coef"] for row in current]
        seed_rows.append({
            "seed": seed,
            "base_best_coef_macro": float(np.mean(base)),
            "norm_cap_best_coef_macro": float(np.mean(norm)),
            "best_coef_macro_delta": float(np.mean(norm) - np.mean(base)),
            "base_best_coef_fisher": fisher_mean_percent(base),
            "norm_cap_best_coef_fisher": fisher_mean_percent(norm),
            "base_best_avg_macro": float(np.mean(base_avg)),
            "norm_cap_best_avg_macro": float(np.mean(norm_avg)),
            "best_avg_macro_delta": float(np.mean(norm_avg) - np.mean(base_avg)),
            "best_coef_wins": sum(row["best_coef_delta"] > 0 for row in current),
            "best_avg_wins": sum(row["best_avg_delta"] > 0 for row in current),
            "new_score_collapse_tasks": sum(
                row["norm_cap_score_collapse"]
                and not row["base_score_collapse"] for row in current
            ),
        })
    write_csv(output / "seed_summary.csv", seed_rows)

    complete = not missing and len(seed_rows) == len(seeds)
    seed0 = next((row for row in seed_rows if row["seed"] == 0), None)
    reproduced = bool(
        seed0
        and seed0["best_coef_wins"] >= 5
        and seed0["best_coef_macro_delta"] >= 1.0
    )
    trajectory_differences = [
        max(
            row.get("base_vs_historical_abs_diff", math.inf),
            row.get("norm_cap_vs_historical_abs_diff", math.inf),
        )
        for row in paired if row["seed"] == 0
    ]
    close_to_historical = bool(
        len(trajectory_differences) == len(TASKS)
        and max(trajectory_differences) <= 0.50
    )
    task_mean_deltas = {
        task: float(np.mean([
            row["best_coef_delta"] for row in paired if row["task"] == task
        ]))
        for task in TASKS
        if len([row for row in paired if row["task"] == task]) == len(seeds)
    }
    macro_deltas = [row["best_coef_macro_delta"] for row in seed_rows]
    stable = bool(
        complete
        and np.mean(macro_deltas) >= 0.5
        and sum(row["best_coef_macro_delta"] > 0 for row in seed_rows) >= 2
        and sum(value >= 0 for value in task_mean_deltas.values()) >= 4
        and sum(row["new_score_collapse_tasks"] for row in seed_rows) == 0
    )
    if not complete:
        decision = "CMSR_HISTORICAL_REVALIDATION_INCOMPLETE"
    elif seed0 is None:
        decision = "CMSR_HISTORICAL_EXTRA_SEEDS_COMPLETE"
    elif reproduced and stable:
        decision = "CMSR_HISTORICAL_SIGNAL_REPRODUCED_AND_STABLE"
    elif reproduced:
        decision = "CMSR_HISTORICAL_SIGNAL_REPRODUCED_BUT_UNSTABLE"
    else:
        decision = "CMSR_HISTORICAL_SIGNAL_NOT_REPRODUCED"
    result = {
        "decision": decision,
        "complete": complete,
        "historical_seed0_score_pattern_reproduced": reproduced,
        "seed0_within_0p50pp_of_historical_trajectory": close_to_historical,
        "multiseed_stable": stable,
        "requested_seeds": seeds,
        "missing": missing,
        "seed_summary": seed_rows,
        "task_mean_best_coef_delta": task_mean_deltas,
        "multiseed_macro_delta_mean": (
            float(np.mean(macro_deltas)) if macro_deltas else None
        ),
        "multiseed_macro_delta_std": (
            float(np.std(macro_deltas)) if macro_deltas else None
        ),
        # Kept for compatibility with the original seed-0/1/2 report.
        "three_seed_macro_delta_mean": (
            float(np.mean(macro_deltas)) if macro_deltas else None
        ),
        "three_seed_macro_delta_std": (
            float(np.std(macro_deltas)) if macro_deltas else None
        ),
    }
    (output / "decision.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Historical dynamic Norm-Capped CMSR revalidation",
        "",
        "Decision: `{}`".format(decision),
        "",
        "| Seed | Base Best | Norm-Cap Best | Delta | Wins | Base Avg | Norm-Cap Avg | Avg Delta |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seed_rows:
        lines.append(
            "| {seed} | {base_best_coef_macro:.2f} | "
            "{norm_cap_best_coef_macro:.2f} | {best_coef_macro_delta:+.2f} | "
            "{best_coef_wins}/6 | {base_best_avg_macro:.2f} | "
            "{norm_cap_best_avg_macro:.2f} | {best_avg_macro_delta:+.2f} |"
            .format(**row)
        )
    lines.extend([
        "",
        "- Historical seed0 5/6 score pattern reproduced: `{}`".format(
            reproduced if seed0 is not None else "not evaluated"
        ),
        "- Seed0 trajectory within 0.50 pp per run: `{}`".format(
            close_to_historical if seed0 is not None else "not evaluated"
        ),
        "- Requested-seed stability gate: `{}`".format(stable),
        "- This is the original dynamic Norm-Cap implementation; later fixed-weight and RNG/BN-isolated variants are not mixed into this report.",
    ])
    (output / "summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(decision)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument(
        "--historical_reference",
        default="manifests/cmsr_historical_5of6_seed0.json",
    )
    args = parser.parse_args()
    summarize(args.root, args.output_dir, args.seeds, args.historical_reference)


if __name__ == "__main__":
    main()
