import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "unordered", "ordered")
GROUPS = {
    "FIS-V": ("TES", "PCS"),
    "RG": ("Ball", "Clubs", "Hoop", "Ribbon"),
    "Overall": TASKS,
}


def fisher_mean(values):
    clipped = np.clip(np.asarray(values, dtype=np.float64), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(clipped))))


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_results(root):
    result = {}
    for path in root.rglob("vsft_result.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            continue
        key = (value["task"], value["method"])
        if key in result:
            raise ValueError("duplicate VSFT result: {} {}".format(*key))
        result[key] = value
    missing = [
        (task, method) for task in TASKS for method in METHODS
        if (task, method) not in result
    ]
    if missing:
        raise FileNotFoundError("missing VSFT results: {}".format(missing))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", default="results/vsft_seed0")
    parser.add_argument("--output_dir", default="reports/vsft_seed0")
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output_dir)
    values = load_results(root)

    per_task = []
    integrity_rows = []
    collapse_rows = []
    for task in TASKS:
        for method in METHODS:
            value = values[(task, method)]
            validation = value["development_validation"]
            test = value["final_test"]
            prototype = test.get("prototype", {})
            per_task.append({
                "task": task,
                "method": method,
                "seed": value["seed"],
                "selected_dev_epoch": value["selected_dev_epoch"],
                "selected_optimizer_steps": value["selected_optimizer_steps"],
                "dev_validation_srcc": validation["srcc"],
                "dev_validation_mse": validation["mse"],
                "fulltrain_optimizer_steps": value["fulltrain_optimizer_steps"],
                "test_srcc": test["srcc"],
                "test_mse": test["mse"],
                "test_mae": test["mae"],
                "test_bias": test["signed_bias"],
                "prediction_std": test["prediction_std"],
                "ground_truth_std": test["ground_truth_std"],
                "std_ratio": test["std_ratio"],
                "score_collapse": test["score_collapse"],
                "hard_occupancy_collapse": prototype.get(
                    "hard_occupancy_collapse", ""
                ),
                "soft_collapse": prototype.get("soft_collapse", ""),
                "parameter_count": value["parameter_count"],
                "training_time": (
                    value["development_training_time"]
                    + value["fulltrain_training_time"]
                ),
            })
            integrity_rows.append(dict(value["protocol_integrity"]))
            collapse_rows.append({
                "task": task,
                "method": method,
                "score_collapse": test["score_collapse"],
                "geometric_collapse": prototype.get(
                    "geometric_collapse", ""
                ),
                "hard_occupancy_collapse": prototype.get(
                    "hard_occupancy_collapse", ""
                ),
                "soft_collapse": prototype.get("soft_collapse", ""),
                "hard_grade_counts": json.dumps(
                    prototype.get("hard_grade_counts", [])
                ),
                "soft_expected_grade_std": prototype.get(
                    "soft_expected_grade_std", ""
                ),
            })
    write_csv(output / "per_task_metrics.csv", per_task)
    write_csv(output / "protocol_integrity.csv", integrity_rows)
    write_csv(output.parent / "vsft_protocol_integrity.csv", integrity_rows)
    write_csv(output / "collapse_summary.csv", collapse_rows)

    macro_rows = []
    for group, tasks in GROUPS.items():
        for method in METHODS:
            rows = [values[(task, method)] for task in tasks]
            srcc = [row["final_test"]["srcc"] for row in rows]
            mse = [row["final_test"]["mse"] for row in rows]
            macro_rows.append({
                "group": group,
                "method": method,
                "arithmetic_macro_srcc": float(np.mean(srcc)),
                "fisher_macro_srcc": fisher_mean(srcc),
                "macro_mse": float(np.mean(mse)),
                "task_count": len(tasks),
            })
    write_csv(output / "macro_summary.csv", macro_rows)

    comparisons = (
        ("ordered_minus_base", "ordered", "base"),
        ("unordered_minus_base", "unordered", "base"),
        ("ordered_minus_unordered", "ordered", "unordered"),
    )
    paired_rows = []
    for name, left, right in comparisons:
        differences = np.asarray([
            values[(task, left)]["final_test"]["srcc"]
            - values[(task, right)]["final_test"]["srcc"]
            for task in TASKS
        ])
        row = {
            "comparison": name,
            "macro_difference": float(differences.mean()),
            "median_paired_difference": float(np.median(differences)),
            "wins": int(np.sum(differences > 0)),
            "ties": int(np.sum(differences == 0)),
            "losses": int(np.sum(differences < 0)),
        }
        row.update({
            task + "_difference": float(difference)
            for task, difference in zip(TASKS, differences)
        })
        paired_rows.append(row)
    write_csv(output / "paired_differences.csv", paired_rows)

    paired = {row["comparison"]: row for row in paired_rows}
    unordered_base = paired["unordered_minus_base"]
    ordered_base = paired["ordered_minus_base"]
    ordered_unordered = paired["ordered_minus_unordered"]
    base_mse = np.mean([
        values[(task, "base")]["final_test"]["mse"] for task in TASKS
    ])
    ordered_mse = np.mean([
        values[(task, "ordered")]["final_test"]["mse"] for task in TASKS
    ])
    ordered_new_collapse = any(
        values[(task, "ordered")]["final_test"]["score_collapse"]
        and not (
            values[(task, "base")]["final_test"]["score_collapse"]
            or values[(task, "unordered")]["final_test"]["score_collapse"]
        )
        for task in TASKS
    )
    prototype_pass = (
        unordered_base["macro_difference"] >= 0.003
        and unordered_base["wins"] + unordered_base["ties"] >= 4
    )
    ordered_pass = all((
        ordered_base["macro_difference"] >= 0.005,
        ordered_base["wins"] + ordered_base["ties"] >= 4,
        ordered_unordered["macro_difference"] >= 0.003,
        ordered_unordered["wins"] + ordered_unordered["ties"] >= 4,
        ordered_unordered["median_paired_difference"] >= 0,
        ordered_mse <= base_mse * 1.02,
        not ordered_new_collapse,
    ))
    if ordered_pass:
        decision = "VSFT_ORDERED_PASS"
    elif not prototype_pass:
        decision = "VSFT_PROTOTYPE_FAIL"
    elif ordered_unordered["macro_difference"] < 0:
        decision = "VSFT_ORDER_FAIL"
    else:
        decision = "VSFT_PROTOTYPE_PASS_ORDER_FAIL"
    decision_payload = {
        "protocol_decision": decision,
        "prototype_pass": bool(prototype_pass),
        "ordered_pass": bool(ordered_pass),
        "unordered_minus_base_macro_srcc": unordered_base["macro_difference"],
        "unordered_non_decline_tasks": (
            unordered_base["wins"] + unordered_base["ties"]
        ),
        "ordered_minus_base_macro_srcc": ordered_base["macro_difference"],
        "ordered_minus_unordered_macro_srcc": (
            ordered_unordered["macro_difference"]
        ),
        "ordered_minus_unordered_median": (
            ordered_unordered["median_paired_difference"]
        ),
        "ordered_non_decline_vs_base": (
            ordered_base["wins"] + ordered_base["ties"]
        ),
        "ordered_non_decline_vs_unordered": (
            ordered_unordered["wins"] + ordered_unordered["ties"]
        ),
        "ordered_macro_mse_relative_change_vs_base": (
            ordered_mse / base_mse - 1.0
        ),
        "ordered_new_score_collapse": bool(ordered_new_collapse),
    }
    (output / "protocol_decision.json").write_text(
        json.dumps(decision_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
