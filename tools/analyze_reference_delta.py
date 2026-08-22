import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
MODES = (
    "absolute", "global_delta", "progressive_mixed_delta",
    "progressive_multimodal_delta",
)
COMPARISONS = (
    ("global_delta", "absolute"),
    ("progressive_mixed_delta", "global_delta"),
    ("progressive_multimodal_delta", "progressive_mixed_delta"),
    ("progressive_multimodal_delta", "absolute"),
    ("progressive_multimodal_delta", "global_delta"),
)


def write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fisher(values):
    values = np.clip(np.asarray(values) / 100.0, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))) * 100.0)


def macro(values):
    return float(np.mean(values))


def comparison_summary(left, right):
    difference = np.asarray(left) - np.asarray(right)
    tolerance = 1e-12
    return {
        "arithmetic_macro_difference": float(difference.mean()),
        "median_difference": float(np.median(difference)),
        "wins": int(np.sum(difference > tolerance)),
        "ties": int(np.sum(np.abs(difference) <= tolerance)),
        "losses": int(np.sum(difference < -tolerance)),
        "non_decline": int(np.sum(difference >= -tolerance)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output_dir)
    metrics = {}
    per_task_rows = []
    best_avg_rows = []
    mse_rows = []
    collapse_rows = []
    reference_rows = []
    cost_rows = []
    pair_rows = []
    bank_rows = []
    for task in TASKS:
        for mode in MODES:
            directory = root / task / mode
            path = directory / "final_metrics.json"
            if not path.exists():
                raise FileNotFoundError(str(path))
            value = json.loads(path.read_text(encoding="utf-8"))
            metrics[(task, mode)] = value
            row = {
                "task": task,
                "mode": mode,
                "best_coef": value["best_coef"],
                "best_avg_coef": value["best_avg_coef"],
                "best_epoch": value["best_epoch"],
                **value["same_checkpoint"],
            }
            per_task_rows.append(row)
            best_avg_rows.append({
                "task": task, "mode": mode,
                "best_avg_coef": value["best_avg_coef"],
            })
            mse_rows.append({
                "task": task, "mode": mode,
                "best_coef": value["best_coef"],
                "mse_at_best_coef": value["same_checkpoint"]["mse"],
                "mae_at_best_coef": value["same_checkpoint"]["mae"],
                "signed_bias_at_best_coef": value["same_checkpoint"]["signed_bias"],
            })
            collapse_rows.append({
                "task": task, "mode": mode,
                "score_collapse": value["same_checkpoint"]["score_collapse"],
                "prediction_std": value["same_checkpoint"]["prediction_std"],
                "ground_truth_std": value["same_checkpoint"]["ground_truth_std"],
                "std_ratio": value["same_checkpoint"]["std_ratio"],
            })
            reference_rows.append({
                "task": task, "mode": mode,
                "reference_prediction_std_mean": value["reference_prediction_std_mean"],
                "reference_prediction_std_p90": value["reference_prediction_std_p90"],
                "clipping_rate": value["same_checkpoint"]["clipping_rate"],
            })
            cost_rows.append({
                "task": task, "mode": mode,
                "total_parameters": value["total_parameters"],
                "added_parameters": value["added_parameters"],
                "peak_gpu_memory_bytes": value["peak_gpu_memory_bytes"],
                "mean_training_time_per_epoch_seconds": value[
                    "mean_training_time_per_epoch_seconds"
                ],
                "test_inference_time_seconds": value[
                    "test_inference_time_seconds"
                ],
                "reference_cache_time_seconds": value[
                    "reference_cache_time_seconds"
                ],
                "reference_bank_storage_bytes": value[
                    "reference_bank_storage_bytes"
                ],
            })
            history = directory / "legacy_history.jsonl"
            for line in history.read_text(encoding="utf-8").splitlines():
                epoch = json.loads(line)
                distribution = epoch["train"]["pair_distribution"]
                if distribution is not None:
                    pair_rows.append({
                        "task": task, "mode": mode,
                        "epoch": epoch["epoch"], **distribution,
                    })
        absolute_trace = json.loads(
            (root / task / "absolute" / "fairness_trace.json").read_text(
                encoding="utf-8"
            )
        )
        bank = json.loads(
            Path(absolute_trace["reference_bank_path"]).read_text(
                encoding="utf-8"
            )
        )
        for reference in bank["references"]:
            bank_rows.append({
                "task": task,
                "label_file_hash": bank["label_file_hash"],
                "selection_rule": bank["selection_rule"],
                **reference,
            })

    macro_rows = []
    for mode in MODES:
        best = [metrics[(task, mode)]["best_coef"] for task in TASKS]
        average = [metrics[(task, mode)]["best_avg_coef"] for task in TASKS]
        mse = [metrics[(task, mode)]["same_checkpoint"]["mse"] for task in TASKS]
        macro_rows.append({
            "mode": mode,
            "arithmetic_macro_best_coef": macro(best),
            "fisher_macro_best_coef": fisher(best),
            "arithmetic_macro_best_avg": macro(average),
            "fisher_macro_best_avg": fisher(average),
            "macro_mse_at_best_coef": macro(mse),
            "collapse_count": sum(
                bool(metrics[(task, mode)]["same_checkpoint"]["score_collapse"])
                for task in TASKS
            ),
        })
    macro_by_mode = {row["mode"]: row for row in macro_rows}
    paired_rows = []
    summaries = {}
    for left, right in COMPARISONS:
        coef_left = [metrics[(task, left)]["best_coef"] for task in TASKS]
        coef_right = [metrics[(task, right)]["best_coef"] for task in TASKS]
        avg_left = [metrics[(task, left)]["best_avg_coef"] for task in TASKS]
        avg_right = [metrics[(task, right)]["best_avg_coef"] for task in TASKS]
        coef_summary = comparison_summary(coef_left, coef_right)
        avg_summary = comparison_summary(avg_left, avg_right)
        summaries[(left, right, "coef")] = coef_summary
        summaries[(left, right, "avg")] = avg_summary
        for task, a, b, c, d in zip(
                TASKS, coef_left, coef_right, avg_left, avg_right):
            paired_rows.append({
                "comparison": left + "_minus_" + right,
                "task": task,
                "best_coef_difference": a - b,
                "best_avg_difference": c - d,
            })
        paired_rows.append({
            "comparison": left + "_minus_" + right,
            "task": "SUMMARY",
            "best_coef_difference": coef_summary["arithmetic_macro_difference"],
            "best_avg_difference": avg_summary["arithmetic_macro_difference"],
            "coef_median": coef_summary["median_difference"],
            "avg_median": avg_summary["median_difference"],
            "coef_wins_ties_losses": "{}/{}/{}".format(
                coef_summary["wins"], coef_summary["ties"], coef_summary["losses"]
            ),
            "avg_wins_ties_losses": "{}/{}/{}".format(
                avg_summary["wins"], avg_summary["ties"], avg_summary["losses"]
            ),
        })

    pmrds = "progressive_multimodal_delta"
    mixed = "progressive_mixed_delta"
    global_mode = "global_delta"
    absolute = "absolute"
    pmrds_vs_abs_coef = summaries[(pmrds, absolute, "coef")]
    pmrds_vs_abs_avg = summaries[(pmrds, absolute, "avg")]
    mixed_vs_global_coef = summaries[(mixed, global_mode, "coef")]
    mixed_vs_global_avg = summaries[(mixed, global_mode, "avg")]
    pmrds_vs_mixed_coef = summaries[(pmrds, mixed, "coef")]
    pmrds_vs_mixed_avg = summaries[(pmrds, mixed, "avg")]
    pmrds_vs_global_coef = summaries[(pmrds, global_mode, "coef")]
    abs_mse = macro_by_mode[absolute]["macro_mse_at_best_coef"]
    pmrds_mse = macro_by_mode[pmrds]["macro_mse_at_best_coef"]
    mse_degradation = (pmrds_mse - abs_mse) / abs_mse
    pmrds_reference_std = [
        metrics[(task, pmrds)]["reference_prediction_std_mean"]
        for task in TASKS
    ]
    gates = {
        "vs_absolute_best_coef": pmrds_vs_abs_coef["arithmetic_macro_difference"] >= 0.5,
        "vs_absolute_best_avg": pmrds_vs_abs_avg["arithmetic_macro_difference"] >= 0.3,
        "vs_absolute_coef_coverage": pmrds_vs_abs_coef["non_decline"] >= 4,
        "vs_absolute_avg_coverage": pmrds_vs_abs_avg["non_decline"] >= 4,
        "progressive_vs_global_best_coef": mixed_vs_global_coef["arithmetic_macro_difference"] >= 0.3,
        "progressive_vs_global_best_avg": mixed_vs_global_avg["arithmetic_macro_difference"] >= 0.0,
        "multimodal_vs_mixed_best_coef": pmrds_vs_mixed_coef["arithmetic_macro_difference"] >= 0.2,
        "multimodal_vs_mixed_best_avg": pmrds_vs_mixed_avg["arithmetic_macro_difference"] >= 0.0,
        "multimodal_vs_mixed_coverage": pmrds_vs_mixed_coef["non_decline"] >= 3,
        "median_vs_absolute": pmrds_vs_abs_coef["median_difference"] >= 0.0,
        "median_vs_global": pmrds_vs_global_coef["median_difference"] >= 0.0,
        "mse_degradation_le_2_percent": mse_degradation <= 0.02,
        "no_new_score_collapse": (
            macro_by_mode[pmrds]["collapse_count"]
            <= macro_by_mode[absolute]["collapse_count"]
        ),
        "reference_std_le_0p10": all(
            value is not None and value <= 0.10
            for value in pmrds_reference_std
        ),
    }
    if all(gates.values()):
        decision = "PMRDS_SCREEN_PASS"
    else:
        global_vs_abs_coef = summaries[(global_mode, absolute, "coef")]
        global_vs_abs_avg = summaries[(global_mode, absolute, "avg")]
        reference_signal = (
            global_vs_abs_coef["arithmetic_macro_difference"] >= 0.5
            and global_vs_abs_avg["arithmetic_macro_difference"] >= 0.3
            and global_vs_abs_coef["non_decline"] >= 4
            and global_vs_abs_avg["non_decline"] >= 4
        )
        decision = (
            "REFERENCE_DELTA_SIGNAL_ONLY"
            if reference_signal else "PMRDS_SCREEN_FAIL"
        )

    write_csv(output / "stage_a_per_task.csv", per_task_rows)
    write_csv(output / "stage_a_macro.csv", macro_rows)
    write_csv(output / "stage_a_best_avg.csv", best_avg_rows)
    write_csv(output / "stage_a_paired_differences.csv", paired_rows)
    write_csv(output / "same_checkpoint_mse.csv", mse_rows)
    write_csv(output / "collapse_summary.csv", collapse_rows)
    write_csv(output / "reference_consistency.csv", reference_rows)
    write_csv(output / "cost_comparison.csv", cost_rows)
    write_csv(output / "pair_distribution.csv", pair_rows)
    write_csv(output / "reference_bank_audit.csv", bank_rows)
    decision_payload = {
        "decision": decision,
        "gates": gates,
        "mse_relative_degradation": mse_degradation,
        "pmrds_reference_std_mean_by_task": dict(zip(TASKS, pmrds_reference_std)),
    }
    (output / "stage_a_gate.json").write_text(
        json.dumps(decision_payload, indent=2) + "\n", encoding="utf-8"
    )
    failed = [name for name, passed in gates.items() if not passed]
    (output / "final_decision.md").write_text(
        "# PMRDS Stage A decision\n\n"
        "Decision: `{}`\n\n"
        "Failed gates: {}\n\n"
        "No mechanism, capacity, Ordered-combination, extra-seed, or external-"
        "dataset experiment has been started.\n".format(
            decision,
            ", ".join(failed) if failed else "none",
        ),
        encoding="utf-8",
    )
    print(decision)


if __name__ == "__main__":
    main()
