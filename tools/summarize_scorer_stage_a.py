import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
MODES = ("original", "segment_mean", "weighted_segment", "fusion_state")
PAIRS = (
    ("segment_mean", "original"),
    ("fusion_state", "original"),
    ("fusion_state", "segment_mean"),
    ("fusion_state", "weighted_segment"),
    ("weighted_segment", "segment_mean"),
)


def write_csv(path, rows, fields=None):
    path = Path(path)
    rows = list(rows)
    if fields is None:
        fields = []
        seen = set()
        for row in rows:
            for field in row:
                if field not in seen:
                    fields.append(field)
                    seen.add(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fisher(values):
    values = np.clip(np.asarray(values, dtype=np.float64), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))))


def load(input_root):
    values = {}
    for task in TASKS:
        for mode in MODES:
            directory = input_root / task / mode
            metrics = json.loads(
                (directory / "final_test_metrics.json").read_text(encoding="utf-8")
            )
            trace = json.loads(
                (directory / "fairness_trace.json").read_text(encoding="utf-8")
            )
            values[(task, mode)] = {
                "metrics": metrics, "trace": trace, "directory": directory,
            }
    return values


def paired(values, first, second):
    differences = np.asarray([
        values[(task, first)]["metrics"]["srcc"]
        - values[(task, second)]["metrics"]["srcc"]
        for task in TASKS
    ])
    return {
        "first": first,
        "second": second,
        "macro_delta_srcc": float(differences.mean()),
        "median_delta_srcc": float(np.median(differences)),
        "wins": int(np.sum(differences > 0)),
        "ties": int(np.sum(differences == 0)),
        "losses": int(np.sum(differences < 0)),
        "non_decline": int(np.sum(differences >= 0)),
        "differences": dict(zip(TASKS, differences.tolist())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", default="results/scorer_stage_a_seed0")
    parser.add_argument("--output_dir", default="reports/scorer")
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    values = load(root)

    per_task = []
    weight_rows = []
    for task in TASKS:
        for mode in MODES:
            value = values[(task, mode)]
            metrics = value["metrics"]
            trace = value["trace"]
            scorer = metrics.get("scorer", {})
            per_task.append({
                "task": task, "mode": mode,
                "test_srcc": metrics["srcc"],
                "test_mse": metrics["mse"],
                "test_mae": metrics["mae"],
                "signed_bias": metrics["signed_bias"],
                "prediction_mean": metrics["prediction_mean"],
                "prediction_std": metrics["prediction_std"],
                "ground_truth_mean": metrics["ground_truth_mean"],
                "ground_truth_std": metrics["ground_truth_std"],
                "std_ratio": metrics["std_ratio"],
                "score_collapse": metrics["score_collapse"],
                "selected_validation_epoch": trace["best_validation_epoch"],
                "beta": scorer.get("mean", {}).get("beta", ""),
            })
            for row in scorer.get("per_video", []):
                weight_rows.append({"task": task, "mode": mode, **row})
    write_csv(output / "stage_a_per_task.csv", per_task)
    write_csv(output / "weight_diagnostics.csv", weight_rows)

    macro = []
    for mode in MODES:
        srcc = [values[(task, mode)]["metrics"]["srcc"] for task in TASKS]
        mse = [values[(task, mode)]["metrics"]["mse"] for task in TASKS]
        macro.append({
            "mode": mode,
            "arithmetic_macro_srcc": float(np.mean(srcc)),
            "fisher_macro_srcc": fisher(srcc),
            "macro_mse": float(np.mean(mse)),
            "score_collapse_count": int(sum(
                bool(values[(task, mode)]["metrics"]["score_collapse"])
                for task in TASKS
            )),
            "mean_beta": (
                "" if mode == "original" else float(np.mean([
                    values[(task, mode)]["metrics"]["scorer"]["mean"]["beta"]
                    for task in TASKS
                ]))
            ),
        })
    write_csv(output / "stage_a_macro.csv", macro)

    pair_summaries = {}
    difference_rows = []
    for first, second in PAIRS:
        summary = paired(values, first, second)
        pair_summaries[first + "_minus_" + second] = summary
        for task, difference in summary["differences"].items():
            difference_rows.append({
                "comparison": first + "-" + second,
                "task": task, "delta_srcc": difference,
            })
        difference_rows.append({
            "comparison": first + "-" + second,
            "task": "ArithmeticMacro",
            "delta_srcc": summary["macro_delta_srcc"],
        })
        difference_rows.append({
            "comparison": first + "-" + second,
            "task": "Median",
            "delta_srcc": summary["median_delta_srcc"],
        })
    write_csv(output / "stage_a_paired_differences.csv", difference_rows)

    original_mse = next(row["macro_mse"] for row in macro if row["mode"] == "original")
    fusion_mse = next(row["macro_mse"] for row in macro if row["mode"] == "fusion_state")
    fusion_original = pair_summaries["fusion_state_minus_original"]
    fusion_weighted = pair_summaries["fusion_state_minus_weighted_segment"]
    new_collapse = any(
        values[(task, "fusion_state")]["metrics"]["score_collapse"]
        and not values[(task, "original")]["metrics"]["score_collapse"]
        for task in TASKS
    )
    mean_beta = float(np.mean([
        values[(task, "fusion_state")]["metrics"]["scorer"]["mean"]["beta"]
        for task in TASKS
    ]))
    checks = {
        "fusion_vs_original_macro_at_least_0p005": bool(
            fusion_original["macro_delta_srcc"] >= 0.005
        ),
        "fusion_non_decline_at_least_4_of_6": bool(
            fusion_original["non_decline"] >= 4
        ),
        "fusion_vs_weighted_macro_at_least_0p003": bool(
            fusion_weighted["macro_delta_srcc"] >= 0.003
        ),
        "fusion_vs_original_median_nonnegative": bool(
            fusion_original["median_delta_srcc"] >= 0
        ),
        "fusion_vs_weighted_median_nonnegative": bool(
            fusion_weighted["median_delta_srcc"] >= 0
        ),
        "macro_mse_degradation_at_most_2_percent": bool(
            fusion_mse <= original_mse * 1.02
        ),
        "no_new_severe_score_collapse": bool(not new_collapse),
        "mean_beta_above_0p02": bool(mean_beta > 0.02),
    }
    passed = all(checks.values())
    temporal_candidates = []
    for mode in ("segment_mean", "weighted_segment"):
        result = paired(values, mode, "original")
        temporal_candidates.append(
            result["macro_delta_srcc"] >= 0.005
            and result["non_decline"] >= 4
            and result["median_delta_srcc"] >= 0
        )
    if passed:
        decision = "FSTES_SCREEN_PASS"
    elif (
            any(temporal_candidates)
            and fusion_weighted["macro_delta_srcc"] < 0.003):
        decision = "TEMPORAL_SCORING_SIGNAL_ONLY"
    else:
        decision = "FSTES_SCREEN_FAIL"

    cost_rows = []
    for mode in MODES:
        traces = [values[(task, mode)]["trace"] for task in TASKS]
        metrics = [values[(task, mode)]["metrics"] for task in TASKS]
        cost_rows.append({
            "mode": mode,
            "mean_total_parameters": float(np.mean([
                row["total_parameter_count"] for row in traces
            ])),
            "mean_added_parameters": float(np.mean([
                row["auxiliary_parameter_count"] for row in traces
            ])),
            "mean_training_time_seconds": float(np.mean([
                row["training_time"] for row in traces
            ])),
            "mean_peak_gpu_memory_bytes": float(np.mean([
                row["peak_cuda_memory_bytes"] for row in traces
            ])),
            "mean_test_inference_time_seconds": float(np.mean([
                row["time"] for row in metrics
            ])),
        })
    write_csv(output / "cost_comparison.csv", cost_rows)

    fusion_rows = [row for row in weight_rows if row["mode"] == "fusion_state"]
    relation_names = (
        "weight_vs_expected_enabled_srcc", "weight_vs_policy_entropy_srcc",
        "weight_vs_rgb_srcc", "weight_vs_flow_srcc", "weight_vs_audio_srcc",
    )
    relations = {
        name: float(np.nanmean([
            float(row[name]) for row in fusion_rows if name in row
        ])) for name in relation_names
    }
    segment_original = pair_summaries["segment_mean_minus_original"]
    weighted_mean = pair_summaries[
        "weighted_segment_minus_segment_mean"
    ]
    near_uniform_fraction = float(np.mean([
        float(row["attention_normalized_entropy"]) >= 0.98
        for row in fusion_rows
    ]))
    near_onehot_fraction = float(np.mean([
        float(row["top1_weight"]) >= 0.90
        or float(row["effective_segment_count"]) <= 1.20
        for row in fusion_rows
    ]))
    calibration_flag = bool(
        fusion_original["macro_delta_srcc"] >= 0.005
        and fusion_mse > original_mse * 1.02
    )
    payload = {
        "decision": decision, "checks": checks,
        "pair_summaries": pair_summaries,
        "fusion_state_relations": relations,
        "fusion_weight_degeneracy": {
            "near_uniform_video_fraction": near_uniform_fraction,
            "near_onehot_video_fraction": near_onehot_fraction,
        },
        "mean_fusion_beta": mean_beta,
        "calibration_module_may_be_needed": calibration_flag,
    }
    lines = [
        "# FSTES Stage-A decision", "",
        "Final decision: `{}`".format(decision), "",
        "1. Original PAMFN pools stage-2 mixed temporal features, performs stage-3 fusion, then applies the original FC/Dropout/BN/ReLU/FC/Sigmoid score head.",
        "2. Segment Mean independent signal gate: `{}`; macro delta={:+.6f}, non-decline={}/6, median={:+.6f}.".format(
            temporal_candidates[0], segment_original["macro_delta_srcc"],
            segment_original["non_decline"],
            segment_original["median_delta_srcc"],
        ),
        "3. Weighted Segment versus Segment Mean: macro delta={:+.6f}, median={:+.6f}, wins/ties/losses={}/{}/{}.".format(
            weighted_mean["macro_delta_srcc"],
            weighted_mean["median_delta_srcc"],
            weighted_mean["wins"], weighted_mean["ties"],
            weighted_mean["losses"],
        ),
        "4. Fusion State versus Weighted Segment: registered contribution gate `{}`; macro delta={:+.6f}, median={:+.6f}.".format(
            checks["fusion_vs_weighted_macro_at_least_0p003"]
            and checks["fusion_vs_weighted_median_nonnegative"],
            fusion_weighted["macro_delta_srcc"],
            fusion_weighted["median_delta_srcc"],
        ),
        "5. Fusion State covers {}/6 non-declining tasks versus Original; per-task differences are `{}`.".format(
            fusion_original["non_decline"],
            fusion_original["differences"],
        ),
        "6. Mean final beta is {:.6f}; module-use gate is {}.".format(
            mean_beta, checks["mean_beta_above_0p02"]
        ),
        "7. Weight degeneration diagnostic: near-uniform fraction={:.4f}, near-onehot fraction={:.4f}; this is not a performance gate.".format(
            near_uniform_fraction, near_onehot_fraction
        ),
        "8. Mean within-video fusion-state relationships: `{}`.".format(relations),
        "9. FSTES independent gate passed: `{}`.".format(passed),
        "10. Ordered + FSTES synergy was not run in Stage A.",
        "11. Contribution status: Ordered Quality Representation remains frozen; Fusion-State-Aware Temporal Evidence Scoring is {} as a second contribution.".format(
            "accepted" if passed else "not accepted"
        ),
        "12. Next step: {}.".format(
            "run Stage B seed0 only; do not start seeds 1/2" if passed else
            "stop scorer development and return to external validation and writing"
        ),
        "",
    ]
    if calibration_flag:
        lines.extend(["`CALIBRATION_MODULE_MAY_BE_NEEDED`", ""])
    lines.extend(["```json", json.dumps(payload, indent=2), "```", ""])
    (output / "final_decision.md").write_text("\n".join(lines), encoding="utf-8")
    print(decision)


if __name__ == "__main__":
    main()
