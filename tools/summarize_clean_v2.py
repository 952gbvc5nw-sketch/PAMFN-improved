#!/usr/bin/env python
"""Summarize the pre-registered Clean-v2 seed-0 comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "coral", "unordered", "ordered")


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


def _fisher(values):
    values = np.clip(values, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))))


def _load_rows(root):
    rows = []
    failures = []
    for task in ACTIONS:
        for method in METHODS:
            directory = root / task / method
            failed = directory / "run_failed_by_score_collapse.json"
            if failed.exists():
                failures.append(json.loads(failed.read_text(encoding="utf-8")))
                continue
            metrics_path = directory / "final_test_metrics.json"
            if not metrics_path.exists():
                raise FileNotFoundError(str(metrics_path))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            trace = json.loads(
                (directory / "fairness_trace.json").read_text(encoding="utf-8")
            )
            history = [
                json.loads(line) for line in
                (directory / "validation_history.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines() if line.strip()
            ]
            epoch = trace["best_validation_epoch"]
            selected = next(row for row in history if row["epoch"] == epoch)
            prototype = metrics.get("prototype", {})
            rows.append({
                "task": task, "method": method, "seed": 0,
                "checkpoint_selection": "collapse_guarded_srcc",
                "checkpoint_epoch": epoch,
                "validation_srcc": selected["validation"]["srcc"],
                "validation_mse": selected["validation"]["mse"],
                "validation_mae": selected["validation"]["mae"],
                "validation_signed_bias": selected["validation"]["signed_bias"],
                "validation_prediction_std": selected["validation"]["prediction_std"],
                "validation_ground_truth_std": selected["validation"]["ground_truth_std"],
                "validation_std_ratio": selected["validation"]["std_ratio"],
                "validation_score_collapse": selected["validation"]["score_collapse"],
                "test_srcc": metrics["srcc"],
                "test_mse": metrics["mse"],
                "test_mae": metrics["mae"],
                "test_signed_bias": metrics["signed_bias"],
                "test_prediction_std": metrics["prediction_std"],
                "test_ground_truth_std": metrics["ground_truth_std"],
                "test_std_ratio": metrics["std_ratio"],
                "score_collapse": metrics["score_collapse"],
                "geometric_collapse": prototype.get("geometric_collapse", False),
                "hard_occupancy_collapse": prototype.get(
                    "hard_occupancy_collapse", False
                ),
                "soft_collapse": prototype.get("soft_collapse", False),
                "hard_grade_counts": json.dumps(
                    prototype.get("hard_grade_counts", [])
                ),
                "soft_expected_grade_std": prototype.get(
                    "soft_expected_grade_std", ""
                ),
                "mean_logit_by_grade": json.dumps(
                    prototype.get("mean_logit_by_grade", [])
                ),
                "config_hash": trace["config_hash"],
                "split_hash": trace["split_hash"],
                "initial_pamfn_state_hash": trace[
                    "initial_pamfn_state_hash"
                ],
                "sample_order_hash": json.dumps([
                    value["sample_order_hash"] for value in trace["epochs"]
                ]),
                "crop_trace_hash": json.dumps([
                    value["crop_trace_hash"] for value in trace["epochs"]
                ]),
                "git_commit": trace["git_commit"],
            })
    return rows, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", default="reports")
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, failures = _load_rows(root)
    _write(output / "clean_v2_same_checkpoint_metrics.csv", rows)
    collapse_rows = [{
        key: row[key] for key in (
            "task", "method", "seed", "validation_score_collapse",
            "score_collapse", "geometric_collapse",
            "hard_occupancy_collapse", "soft_collapse",
            "test_prediction_std", "test_ground_truth_std",
            "test_std_ratio",
        )
    } for row in rows]
    for value in failures:
        collapse_rows.append({
            "task": value["task"], "method": value["method"],
            "seed": value["seed"],
            "validation_score_collapse": "all_epochs",
            "score_collapse": "not_tested",
        })
    _write(output / "clean_v2_collapse.csv", collapse_rows)

    by_key = {(row["task"], row["method"]): row for row in rows}
    comparisons = (
        ("ordered", "base"), ("ordered", "unordered"),
        ("ordered", "coral"), ("unordered", "base"),
    )
    differences = []
    overall = {}
    complete = not failures and len(rows) == len(ACTIONS) * len(METHODS)
    if complete:
        for left, right in comparisons:
            task_rows = []
            for task in ACTIONS:
                a, b = by_key[(task, left)], by_key[(task, right)]
                row = {
                    "comparison": f"{left}-{right}", "scope": task,
                    "delta_srcc": a["test_srcc"] - b["test_srcc"],
                    "delta_mse": a["test_mse"] - b["test_mse"],
                    "non_decline": a["test_srcc"] >= b["test_srcc"],
                    "new_score_collapse": (
                        a["score_collapse"] and not b["score_collapse"]
                    ),
                }
                differences.append(row)
                task_rows.append(row)
            summary = {
                "comparison": f"{left}-{right}", "scope": "Overall",
                "delta_srcc": float(np.mean([
                    value["delta_srcc"] for value in task_rows
                ])),
                "median_delta_srcc": float(np.median([
                    value["delta_srcc"] for value in task_rows
                ])),
                "non_decline": sum(value["non_decline"] for value in task_rows),
                "new_score_collapse": sum(
                    value["new_score_collapse"] for value in task_rows
                ),
            }
            differences.append(summary)
            overall[f"{left}-{right}"] = summary
    _write(output / "clean_v2_paired_differences.csv", differences)

    macro = {}
    if complete:
        for method in METHODS:
            selected = [by_key[(task, method)] for task in ACTIONS]
            srcc = [value["test_srcc"] for value in selected]
            macro[method] = {
                "arithmetic": float(np.mean(srcc)),
                "fisher": _fisher(srcc),
                "mse": float(np.mean([
                    value["test_mse"] for value in selected
                ])),
                "collapse_count": sum(
                    value["score_collapse"] for value in selected
                ),
            }
        ordered_base = overall["ordered-base"]
        ordered_unordered = overall["ordered-unordered"]
        mse_change = (
            macro["ordered"]["mse"] - macro["base"]["mse"]
        ) / macro["base"]["mse"]
        passes = bool(
            ordered_base["delta_srcc"] >= 0.005
            and ordered_base["non_decline"] >= 4
            and ordered_unordered["delta_srcc"] >= 0.003
            and ordered_unordered["non_decline"] >= 4
            and mse_change <= 0.02
            and max(
                overall["ordered-base"]["new_score_collapse"],
                overall["ordered-unordered"]["new_score_collapse"],
            ) == 0
        )
        unstable = bool(
            ordered_unordered["delta_srcc"] > 0
            and ordered_unordered["median_delta_srcc"] < 0
        )
        prototype_value = bool(
            ordered_base["delta_srcc"] > 0
            and overall["unordered-base"]["delta_srcc"] > 0
        )
        conclusion = "A" if passes else ("B" if prototype_value else "C")
    else:
        mse_change = float("nan")
        unstable = False
        passes = False
        conclusion = "C"

    decision = {
        "conclusion": conclusion,
        "current_ordered_survives_clean_v2": passes,
        "enter_continuous_anchor_screen": conclusion == "B",
        "unstable_order_gain": unstable,
        "macro": macro,
        "ordered_macro_mse_relative_change_vs_base": mse_change,
        "failed_runs": failures,
        "pre_registered_thresholds": {
            "ordered_minus_base_macro_srcc": 0.005,
            "ordered_vs_base_non_decline_tasks": 4,
            "ordered_minus_unordered_macro_srcc": 0.003,
            "ordered_vs_unordered_non_decline_tasks": 4,
            "macro_mse_relative_degradation": 0.02,
            "new_score_collapse": 0,
        },
    }
    (output / "clean_v2_decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    meaning = {
        "A": "保留当前 Ordered 主线；本轮停止，不实现 Continuous。",
        "B": "当前 Prototype 有价值但显式 Order 不稳定；允许进入 Continuous 初筛。",
        "C": "停止显式 Ordered Prototype 主线；本轮不再增加 Order 模块。",
    }[conclusion]
    table = [
        "| Method | Arithmetic SRCC | Fisher SRCC | Macro MSE | Collapse |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        if method in macro:
            value = macro[method]
            table.append(
                "| {} | {:.2f} | {:.2f} | {:.6f} | {} |".format(
                    method, value["arithmetic"] * 100,
                    value["fisher"] * 100, value["mse"],
                    value["collapse_count"],
                )
            )
    (output / "clean_v2_summary.md").write_text(
        "# Clean Protocol v2 summary\n\n"
        "Checkpoint selection: frozen collapse guard → highest validation "
        "SRCC → logged-SRCC tie-break by validation MSE.\n\n"
        + "\n".join(table) + "\n\n"
        + f"预注册唯一结论：**{conclusion}**。{meaning}\n\n"
        + f"unstable_order_gain: **{unstable}**。\n\n"
        + "详细判定见 `clean_v2_decision.json`。\n",
        encoding="utf-8",
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
