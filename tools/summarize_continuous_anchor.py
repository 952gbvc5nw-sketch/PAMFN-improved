#!/usr/bin/env python
"""Summarize the pre-registered three-task continuous-anchor screen."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np



TASKS = ("PCS", "Hoop", "Clubs")
METHODS = (
    "current_unordered", "current_ordered",
    "unordered_continuous", "ordered_continuous",
)


def _write(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load(root, task, method):
    directory = root / task / method
    metrics = json.loads(
        (directory / "final_test_metrics.json").read_text(encoding="utf-8")
    )
    trace = json.loads(
        (directory / "fairness_trace.json").read_text(encoding="utf-8")
    )
    history = [
        json.loads(line) for line in
        (directory / "validation_history.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() if line.strip()
    ]
    selected = next(
        value for value in history
        if value["epoch"] == trace["best_validation_epoch"]
    )
    prototype = metrics.get("prototype", {})
    alignment = metrics.get("prototype_score_alignment", {})
    return {
        "task": task, "method": method, "seed": 0,
        "epoch": trace["best_validation_epoch"],
        "validation_srcc": selected["validation"]["srcc"],
        "validation_mse": selected["validation"]["mse"],
        "validation_mae": selected["validation"]["mae"],
        "validation_signed_bias": selected["validation"]["signed_bias"],
        "validation_prediction_std": selected["validation"]["prediction_std"],
        "validation_ground_truth_std": selected["validation"]["ground_truth_std"],
        "validation_std_ratio": selected["validation"]["std_ratio"],
        "validation_score_collapse": selected["validation"]["score_collapse"],
        "test_srcc": metrics["srcc"], "test_mse": metrics["mse"],
        "test_mae": metrics["mae"],
        "test_bias": metrics["signed_bias"],
        "test_std_ratio": metrics["std_ratio"],
        "score_collapse": metrics["score_collapse"],
        "hard_occupancy": json.dumps(
            prototype.get("hard_grade_counts", [])
        ),
        "soft_expected_grade_std": prototype.get(
            "soft_expected_grade_std", ""
        ),
        "soft_collapse": prototype.get("soft_collapse", False),
        "prototype_logits": json.dumps(
            prototype.get("mean_logit_by_grade", [])
        ),
        "grade_centers": json.dumps(prototype.get("grade_centers", [])),
        "proto_expected_vs_gt_srcc": alignment.get(
            "expected_vs_ground_truth_srcc", ""
        ),
        "proto_expected_vs_gt_mse": alignment.get(
            "expected_vs_ground_truth_mse", ""
        ),
        "proto_expected_vs_main_srcc": alignment.get(
            "expected_vs_main_score_srcc", ""
        ),
        "proto_expected_vs_main_pearson": alignment.get(
            "expected_vs_main_score_pearson", ""
        ),
        "git_commit": trace["git_commit"],
        "config_hash": trace["config_hash"],
        "split_hash": trace["split_hash"],
        "initial_pamfn_state_hash": trace["initial_pamfn_state_hash"],
        "sample_order_hash": json.dumps([
            value["sample_order_hash"] for value in trace["epochs"]
        ]),
        "crop_trace_hash": json.dumps([
            value["crop_trace_hash"] for value in trace["epochs"]
        ]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--clean_v2_root", default="results/clean_v2/seed0")
    parser.add_argument("--output_dir", default="reports")
    args = parser.parse_args()
    root, clean_root = Path(args.root), Path(args.clean_v2_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for task in TASKS:
        for method in METHODS:
            failure_path = (
                root / task / method
                / "run_failed_by_score_collapse.json"
            )
            if failure_path.exists():
                failure = json.loads(
                    failure_path.read_text(encoding="utf-8")
                )
                failures.append(failure)
                rows.append({
                    "task": task, "method": method, "seed": 0,
                    "status": "run_failed_by_score_collapse",
                })
            else:
                rows.append(_load(root, task, method))
    _write(output / "continuous_anchor_metrics.csv", rows)
    alignment_rows = [{
        key: row[key] for key in (
            "task", "method", "grade_centers", "hard_occupancy",
            "soft_expected_grade_std", "soft_collapse",
            "proto_expected_vs_gt_srcc", "proto_expected_vs_gt_mse",
            "proto_expected_vs_main_srcc",
            "proto_expected_vs_main_pearson",
        )
    } for row in rows
        if "continuous" in row["method"] and "test_srcc" in row]
    _write(output / "prototype_score_alignment.csv", alignment_rows)

    if failures:
        decision = {
            "status": "explicit_order_constraint_not_sufficiently_stable",
            "passed": False,
            "failed_runs": failures,
            "reason": "one or more runs failed all validation epochs by score collapse",
        }
        (output / "continuous_anchor_decision.json").write_text(
            json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (output / "continuous_anchor_screen.md").write_text(
            "# Continuous Score-Anchored Prototype screen\n\n"
            "预注册判定：**explicit_order_constraint_not_sufficiently_stable**。\n\n"
            "至少一个 run 的所有 validation epoch 均发生 severe score "
            "collapse；未访问该 run 的 test，也未放宽阈值。\n",
            encoding="utf-8",
        )
        print(json.dumps(decision, ensure_ascii=False, indent=2))
        return

    by_key = {(row["task"], row["method"]): row for row in rows}
    ordered_delta = []
    current_delta = []
    ordered_mse = []
    base_mse = []
    new_collapse = 0
    positive_alignment = True
    soft_collapse = 0
    for task in TASKS:
        ordered = by_key[(task, "ordered_continuous")]
        unordered = by_key[(task, "unordered_continuous")]
        current = by_key[(task, "current_ordered")]
        ordered_delta.append(ordered["test_srcc"] - unordered["test_srcc"])
        current_delta.append(ordered["test_srcc"] - current["test_srcc"])
        ordered_mse.append(ordered["test_mse"])
        base = json.loads(
            (clean_root / task / "base" / "final_test_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        base_mse.append(base["mse"])
        new_collapse += bool(
            ordered["score_collapse"] and not base["score_collapse"]
        )
        value = ordered["proto_expected_vs_gt_srcc"]
        positive_alignment = bool(
            positive_alignment and value != ""
            and np.isfinite(float(value)) and float(value) > 0
        )
        soft_collapse += bool(ordered["soft_collapse"])
    macro_order_delta = float(np.mean(ordered_delta))
    macro_current_delta = float(np.mean(current_delta))
    wins = sum(value >= 0 for value in ordered_delta)
    mse_change = (
        float(np.mean(ordered_mse)) - float(np.mean(base_mse))
    ) / float(np.mean(base_mse))
    passed = bool(
        macro_order_delta >= 0.003
        and wins >= 2
        and macro_current_delta >= 0.002
        and mse_change <= 0.02
        and new_collapse == 0
        and positive_alignment
        and soft_collapse == 0
    )
    decision = {
        "status": (
            "continuous_score_anchor_screen_passed"
            if passed else
            "explicit_order_constraint_not_sufficiently_stable"
        ),
        "passed": passed,
        "ordered_continuous_minus_unordered_continuous_macro_srcc": (
            macro_order_delta
        ),
        "ordered_continuous_non_decline_tasks": wins,
        "ordered_continuous_minus_current_ordered_macro_srcc": (
            macro_current_delta
        ),
        "ordered_continuous_macro_mse_relative_change_vs_base": mse_change,
        "new_score_collapse": new_collapse,
        "all_tasks_positive_proto_expected_score_srcc": positive_alignment,
        "ordered_continuous_soft_collapse_count": soft_collapse,
    }
    (output / "continuous_anchor_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "continuous_anchor_screen.md").write_text(
        "# Continuous Score-Anchored Prototype screen\n\n"
        f"预注册判定：**{decision['status']}**。\n\n"
        f"OrderedContinuous - UnorderedContinuous macro SRCC: "
        f"{macro_order_delta * 100:+.2f}。\n\n"
        f"任务非下降数：{wins}/3。\n\n"
        f"OrderedContinuous - Current Ordered macro SRCC: "
        f"{macro_current_delta * 100:+.2f}。\n\n"
        f"Macro MSE 相对 Base：{mse_change * 100:+.2f}%。\n\n"
        "本脚本到此停止，不会自动启动六任务或 seed1/2。\n",
        encoding="utf-8",
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
