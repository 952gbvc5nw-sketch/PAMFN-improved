import argparse
import csv
import json
import math
import statistics
from pathlib import Path


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "temporal", "cmsr")
MODE_BY_METHOD = {
    "base": "none",
    "temporal": "temporal_masked_recovery",
    "cmsr": "cmsr",
}


def _mean(values):
    return sum(values) / len(values)


def _fisher(values):
    clipped = [max(-0.999999, min(0.999999, value / 100.0)) for value in values]
    return math.tanh(_mean([math.atanh(value) for value in clipped])) * 100.0


def _write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    results = {}
    per_task_rows = []
    checkpoint_rows = []
    collapse_rows = []
    for task in TASKS:
        results[task] = {}
        for method in METHODS:
            path = root / task / method / "stage_a_result.json"
            if not path.exists():
                raise FileNotFoundError("missing Stage-A result: {}".format(path))
            value = json.loads(path.read_text(encoding="utf-8"))
            if (
                    value.get("task") != task
                    or value.get("seed") != 0
                    or value.get("mode") != MODE_BY_METHOD[method]
                    or value.get("evaluation_protocol") != "legacy"):
                raise ValueError("CMSR_STAGE_A_RESULT_IDENTITY_MISMATCH: " + str(path))
            if value.get("recovery_modules_in_scoring_checkpoint"):
                raise ValueError("CMSR recovery module leaked into scoring checkpoint")
            same = value["same_checkpoint"]
            if abs(float(same["srcc"]) - float(value["best_coef"])) > 1e-8:
                raise ValueError("CMSR Stage-A Best Coef checkpoint mismatch")
            results[task][method] = value
            per_task_rows.append({
                "task": task,
                "method": method,
                "best_coef": value["best_coef"],
                "best_avg_coef": value["best_avg_coef"],
                "min_loss": value["min_loss_x100"] / 100.0,
                "min_avg_loss": value["min_avg_loss_x100"] / 100.0,
                "mse_at_best_coef": same["mse"],
                "mae_at_best_coef": same["mae"],
                "signed_bias_at_best_coef": same["signed_bias"],
                "prediction_std": same["prediction_std"],
                "ground_truth_std": same["ground_truth_std"],
                "std_ratio": same["std_ratio"],
                "score_collapse": same["score_collapse"],
                "best_checkpoint_srcc": same["srcc"],
            })
            checkpoint_rows.append({
                "task": task,
                "method": method,
                **same,
            })
            collapse_rows.append({
                "task": task,
                "method": method,
                "prediction_std": same["prediction_std"],
                "ground_truth_std": same["ground_truth_std"],
                "std_ratio": same["std_ratio"],
                "score_collapse": same["score_collapse"],
            })

        values = list(results[task].values())
        for field in (
                "initial_score_head_hash", "supervised_train_order_hash",
                "supervised_crop_trace_hash"):
            if len({value[field] for value in values}) != 1:
                raise ValueError(
                    "CMSR_STAGE_A_FAIRNESS_MISMATCH: {} {}".format(task, field)
                )

    macro_rows = []
    macro = {}
    for method in METHODS:
        values = [results[task][method] for task in TASKS]
        coefs = [value["best_coef"] for value in values]
        avg_coefs = [value["best_avg_coef"] for value in values]
        mses = [value["same_checkpoint"]["mse"] for value in values]
        macro[method] = {
            "best_coef_arithmetic": _mean(coefs),
            "best_coef_fisher": _fisher(coefs),
            "best_avg_arithmetic": _mean(avg_coefs),
            "best_avg_fisher": _fisher(avg_coefs),
            "mse_at_best_coef": _mean(mses),
        }
        macro_rows.append({"method": method, **macro[method]})

    paired_rows = []
    differences = {}
    for left, right in (
            ("cmsr", "base"),
            ("temporal", "base"),
            ("cmsr", "temporal")):
        key = left + "_minus_" + right
        coef = [
            results[task][left]["best_coef"]
            - results[task][right]["best_coef"]
            for task in TASKS
        ]
        avg = [
            results[task][left]["best_avg_coef"]
            - results[task][right]["best_avg_coef"]
            for task in TASKS
        ]
        differences[key] = {"coef": coef, "avg": avg}
        for task, coef_difference, avg_difference in zip(TASKS, coef, avg):
            paired_rows.append({
                "comparison": key,
                "task": task,
                "best_coef_difference": coef_difference,
                "best_avg_difference": avg_difference,
            })
        paired_rows.append({
            "comparison": key,
            "task": "macro",
            "best_coef_difference": _mean(coef),
            "best_avg_difference": _mean(avg),
        })
        paired_rows.append({
            "comparison": key,
            "task": "median",
            "best_coef_difference": statistics.median(coef),
            "best_avg_difference": statistics.median(avg),
        })

    cmsr_base = differences["cmsr_minus_base"]
    cmsr_temporal = differences["cmsr_minus_temporal"]
    mse_worsening = (
        macro["cmsr"]["mse_at_best_coef"]
        - macro["base"]["mse_at_best_coef"]
    ) / macro["base"]["mse_at_best_coef"]
    new_collapse = sum(
        bool(results[task]["cmsr"]["same_checkpoint"]["score_collapse"])
        and not bool(results[task]["base"]["same_checkpoint"]["score_collapse"])
        for task in TASKS
    )
    checks = {
        "cmsr_vs_base_best_coef_macro_0p5": _mean(cmsr_base["coef"]) >= 0.5,
        "cmsr_vs_base_best_avg_macro_0p3": _mean(cmsr_base["avg"]) >= 0.3,
        "cmsr_vs_base_best_coef_at_least_4_tasks": sum(
            value >= 0 for value in cmsr_base["coef"]
        ) >= 4,
        "cmsr_vs_base_best_avg_at_least_4_tasks": sum(
            value >= 0 for value in cmsr_base["avg"]
        ) >= 4,
        "cmsr_vs_temporal_best_coef_macro_0p3": (
            _mean(cmsr_temporal["coef"]) >= 0.3
        ),
        "cmsr_vs_temporal_best_avg_macro_nonnegative": (
            _mean(cmsr_temporal["avg"]) >= 0
        ),
        "cmsr_vs_temporal_best_coef_at_least_3_tasks": sum(
            value >= 0 for value in cmsr_temporal["coef"]
        ) >= 3,
        "median_cmsr_vs_base_nonnegative": (
            statistics.median(cmsr_base["coef"]) >= 0
        ),
        "median_cmsr_vs_temporal_nonnegative": (
            statistics.median(cmsr_temporal["coef"]) >= 0
        ),
        "mse_worsening_at_most_2pct": mse_worsening <= 0.02,
        "no_new_score_collapse": new_collapse == 0,
    }
    screen_pass = all(checks.values())
    if screen_pass:
        decision = "CMSR_SCREEN_PASS"
    else:
        temporal_base = differences["temporal_minus_base"]
        recovery_signal = (
            _mean(temporal_base["coef"]) > 0
            and _mean(temporal_base["avg"]) > 0
            and _mean(cmsr_base["coef"]) > 0
            and _mean(cmsr_base["avg"]) > 0
        )
        decision = (
            "MASKED_RECOVERY_SIGNAL_ONLY"
            if recovery_signal else "CMSR_SCREEN_FAIL"
        )

    gate = {
        "decision": decision,
        "checks": checks,
        "diagnostics": {
            "cmsr_minus_base_best_coef_macro": _mean(cmsr_base["coef"]),
            "cmsr_minus_base_best_avg_macro": _mean(cmsr_base["avg"]),
            "cmsr_minus_temporal_best_coef_macro": _mean(cmsr_temporal["coef"]),
            "cmsr_minus_temporal_best_avg_macro": _mean(cmsr_temporal["avg"]),
            "cmsr_minus_base_best_coef_median": statistics.median(cmsr_base["coef"]),
            "cmsr_minus_temporal_best_coef_median": statistics.median(cmsr_temporal["coef"]),
            "cmsr_macro_mse_relative_worsening": mse_worsening,
            "new_score_collapse_tasks": new_collapse,
        },
    }

    _write_csv(output / "stage_a_per_task.csv", per_task_rows)
    _write_csv(output / "stage_a_macro.csv", macro_rows)
    _write_csv(output / "stage_a_best_avg.csv", [
        {
            "task": task,
            **{
                method: results[task][method]["best_avg_coef"]
                for method in METHODS
            },
        }
        for task in TASKS
    ])
    _write_csv(output / "stage_a_paired_differences.csv", paired_rows)
    _write_csv(output / "same_checkpoint_mse.csv", checkpoint_rows)
    _write_csv(output / "collapse_summary.csv", collapse_rows)
    (output / "stage_a_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )

    failed = [name for name, passed in checks.items() if not passed]
    lines = [
        "# CMSR Stage A decision", "",
        "Decision: `{}`".format(decision), "",
        "## Gate checks", "",
    ]
    lines.extend(
        "- {}: `{}`".format(name, passed)
        for name, passed in checks.items()
    )
    lines.extend(("", "## Failed checks", ""))
    lines.extend(["- " + name for name in failed] if failed else ["- None"])
    lines.extend(("", "## Next action", ""))
    lines.append(
        "Proceed to Ordered + CMSR Stage B only after review."
        if decision == "CMSR_SCREEN_PASS"
        else "Stop before Stage B and review the negative result."
    )
    (output / "final_decision.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
