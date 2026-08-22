#!/usr/bin/env python
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "coral", "unordered", "ordered")
GROUPS = {
    "FIS-V": ("TES", "PCS"),
    "RG": ("Ball", "Clubs", "Hoop", "Ribbon"),
    "Overall": ACTIONS,
}


def _write(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _fisher(values):
    value = np.clip(values, -.999999, .999999)
    return float(np.tanh(np.mean(np.arctanh(value))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in ACTIONS:
        for method in METHODS:
            directory = root / task / method
            metrics = json.loads(
                (directory / "final_test_metrics.json").read_text()
            )
            trace = json.loads(
                (directory / "fairness_trace.json").read_text()
            )
            history = [
                json.loads(line) for line in
                (directory / "validation_history.jsonl").read_text().splitlines()
                if line.strip()
            ]
            best = next(
                value for value in history
                if value["epoch"] == trace["best_validation_epoch"]
            )
            prototype = metrics.get("prototype", {})
            row = {
                "task": task, "method": method, "seed": 0,
                "best_validation_epoch": trace["best_validation_epoch"],
                "validation_srcc": best["validation"]["srcc"],
                "test_srcc": metrics["srcc"],
                "test_mse": metrics["mse"],
                "test_mae": metrics["mae"],
                "signed_bias": metrics["signed_bias"],
                "prediction_mean": metrics["prediction_mean"],
                "prediction_std": metrics["prediction_std"],
                "prediction_min": metrics["prediction_min"],
                "prediction_max": metrics["prediction_max"],
                "ground_truth_mean": metrics["ground_truth_mean"],
                "ground_truth_std": metrics["ground_truth_std"],
                "std_ratio": metrics["std_ratio"],
                "geometric_collapse": prototype.get(
                    "geometric_collapse", False
                ),
                "hard_occupancy_collapse": prototype.get(
                    "hard_occupancy_collapse", False
                ),
                "soft_collapse": prototype.get("soft_collapse", False),
                "score_collapse": metrics["score_collapse"],
                "true_grade_counts": json.dumps(
                    prototype.get("true_grade_counts", [])
                ),
                "hard_grade_counts": json.dumps(
                    prototype.get("hard_grade_counts", [])
                ),
                "soft_expected_grade_mean": prototype.get(
                    "soft_expected_grade_mean", ""
                ),
                "soft_expected_grade_std": prototype.get(
                    "soft_expected_grade_std", ""
                ),
                "mean_probability_by_grade": json.dumps(
                    prototype.get("mean_probability_by_grade", [])
                ),
                "mean_logit_by_grade": json.dumps(
                    prototype.get("mean_logit_by_grade", [])
                ),
                "training_time": trace["training_time"],
                "parameter_count": trace["total_parameter_count"],
                "auxiliary_parameter_count": trace[
                    "auxiliary_parameter_count"
                ],
                "peak_cuda_memory_bytes": trace[
                    "peak_cuda_memory_bytes"
                ],
            }
            rows.append(row)
    _write(output / "per_task_same_checkpoint_metrics.csv", rows)
    _write(output / "collapse_summary.csv", [{
        key: row[key] for key in (
            "task", "method", "seed", "geometric_collapse",
            "hard_occupancy_collapse", "soft_collapse",
            "score_collapse", "prediction_std", "ground_truth_std",
        )
    } for row in rows])

    macro = []
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        for group, tasks in GROUPS.items():
            selected = [row for row in method_rows if row["task"] in tasks]
            srcc = [row["test_srcc"] for row in selected]
            macro.append({
                "method": method, "group": group,
                "macro_arithmetic_srcc": float(np.mean(srcc)),
                "macro_fisher_srcc": _fisher(srcc),
                "macro_mse": float(np.mean([
                    row["test_mse"] for row in selected
                ])),
            })
    _write(output / "macro_summary.csv", macro)

    pairs = (
        ("ordered", "base"), ("ordered", "unordered"),
        ("ordered", "coral"), ("coral", "base"),
    )
    differences = []
    by_key = {(row["task"], row["method"]): row for row in rows}
    for left, right in pairs:
        task_rows = []
        for task in ACTIONS:
            first, second = by_key[(task, left)], by_key[(task, right)]
            value = {
                "comparison": f"{left}-{right}", "scope": task,
                "delta_srcc": first["test_srcc"] - second["test_srcc"],
                "delta_mse": first["test_mse"] - second["test_mse"],
                "srcc_win": first["test_srcc"] > second["test_srcc"],
                "mse_win": first["test_mse"] < second["test_mse"],
                "non_decline": first["test_srcc"] >= second["test_srcc"],
                "new_score_collapse": first["score_collapse"] and not second["score_collapse"],
                "resolved_score_collapse": second["score_collapse"] and not first["score_collapse"],
            }
            differences.append(value); task_rows.append(value)
        differences.append({
            "comparison": f"{left}-{right}", "scope": "Overall",
            "delta_srcc": float(np.mean([r["delta_srcc"] for r in task_rows])),
            "delta_mse": float(np.mean([r["delta_mse"] for r in task_rows])),
            "srcc_win": sum(r["srcc_win"] for r in task_rows),
            "mse_win": sum(r["mse_win"] for r in task_rows),
            "non_decline": sum(r["non_decline"] for r in task_rows),
            "new_score_collapse": sum(r["new_score_collapse"] for r in task_rows),
            "resolved_score_collapse": sum(r["resolved_score_collapse"] for r in task_rows),
        })
    _write(output / "paired_differences.csv", differences)
    macro_lookup = {
        (row["method"], row["group"]): row for row in macro
    }
    overall = {
        row["comparison"]: row
        for row in differences if row["scope"] == "Overall"
    }
    ordered_base = overall["ordered-base"]
    ordered_unordered = overall["ordered-unordered"]
    ordered_coral = overall["ordered-coral"]
    coral_ordered_delta = -ordered_coral["delta_srcc"]
    coral_task_wins = sum(
        by_key[(task, "coral")]["test_srcc"]
        > by_key[(task, "ordered")]["test_srcc"]
        for task in ACTIONS
    )
    ordered_mse = macro_lookup[("ordered", "Overall")]["macro_mse"]
    base_mse = macro_lookup[("base", "Overall")]["macro_mse"]
    mse_degradation = (ordered_mse - base_mse) / base_mse
    new_score_collapse = max(
        ordered_base["new_score_collapse"],
        ordered_unordered["new_score_collapse"],
    )
    if ordered_base["delta_srcc"] <= 0:
        direction = "D"
        statement = "Ordered在Clean Protocol下不能超过Base"
    elif (
            ordered_coral["delta_srcc"] >= 0.003
            and ordered_coral["non_decline"] >= 4):
        direction = "A"
        statement = "Ordered明确优于CORAL"
    elif coral_ordered_delta >= 0.003 and coral_task_wins >= 4:
        direction = "C"
        statement = "CORAL明确优于Ordered"
    else:
        direction = "B"
        statement = "Ordered与CORAL基本持平"
    enter_multiseed = bool(
        ordered_base["delta_srcc"] >= 0.005
        and ordered_base["non_decline"] >= 4
        and ordered_unordered["delta_srcc"] >= 0.003
        and mse_degradation <= 0.02
        and new_score_collapse == 0
        and direction != "C"
    )
    decision = {
        "direction": direction,
        "statement": statement,
        "enter_seed_1_2": enter_multiseed,
        "criteria": {
            "ordered_minus_base_macro_srcc": ordered_base["delta_srcc"],
            "ordered_vs_base_non_decline_tasks": ordered_base["non_decline"],
            "ordered_minus_unordered_macro_srcc": ordered_unordered["delta_srcc"],
            "ordered_macro_mse_relative_change_vs_base": mse_degradation,
            "new_score_collapse_vs_base_or_unordered": new_score_collapse,
            "ordered_minus_coral_macro_srcc": ordered_coral["delta_srcc"],
            "ordered_vs_coral_non_decline_tasks": ordered_coral["non_decline"],
        },
    }
    (output / "direction_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "direction_decision.md").write_text(
        "# 预注册方向判定\n\n"
        f"结论：**{direction}. {statement}**。\n\n"
        f"是否进入 seed 1/2：**{enter_multiseed}**。\n\n"
        "判定完全由 `direction_decision.json` 中的预注册指标产生；"
        "脚本不会自动启动 seed 1/2。\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
