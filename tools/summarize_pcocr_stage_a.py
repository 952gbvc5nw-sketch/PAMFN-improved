"""Summarize the frozen six-task seed-0 PC-OCR Stage A screen.

Scientific No-Go decisions are successful completions.  A non-zero exit is
reserved for incomplete or internally inconsistent experiment artifacts.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("ordered", "npair", "fixed", "pcocr")


def _mean(values):
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else float("nan")


def _median(values):
    values = [float(value) for value in values if value is not None]
    return float(np.median(values)) if values else float("nan")


def _write_csv(path, rows):
    rows = list(rows)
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


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _history(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _component(record, name, default=0.0):
    return float(record.get("components", {}).get(name, default))


def _quarter_reduction(values):
    values = [float(value) for value in values]
    if not values:
        return float("nan")
    width = max(1, int(math.ceil(len(values) / 4.0)))
    early = _mean(values[:width])
    late = _mean(values[-width:])
    if abs(early) <= 1e-12:
        return 0.0
    return (early - late) / abs(early)


def _paired(rows_by_key, left, right):
    result = []
    for task in TASKS:
        lhs = rows_by_key[(task, left)]
        rhs = rows_by_key[(task, right)]
        result.append({
            "task": task,
            "comparison": f"{left}_minus_{right}",
            "delta_best_coef": lhs["best_coef"] - rhs["best_coef"],
            "delta_best_avg_coef": (
                lhs["best_avg_coef"] - rhs["best_avg_coef"]
            ),
            "relative_checkpoint_mse": (
                lhs["checkpoint_mse"] / max(rhs["checkpoint_mse"], 1e-12)
                - 1.0
            ),
            "new_score_collapse": bool(
                lhs["checkpoint_score_collapse"]
                and not rhs["checkpoint_score_collapse"]
            ),
        })
    return result


def _macro_delta(pairs, field):
    return _mean(row[field] for row in pairs)


def _count_nondecline(pairs, field):
    return sum(float(row[field]) >= 0.0 for row in pairs)


def _leave_one_out_nonnegative(pairs, field):
    values = [float(row[field]) for row in pairs]
    return min(_mean(values[:i] + values[i + 1:]) for i in range(len(values))) >= 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/pcocr_stage_a_seed0")
    parser.add_argument("--output_dir", default="reports/pcocr")
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    missing = []
    per_run = []
    histories = {}
    mechanisms = {}
    fairness_rows = []
    for task in TASKS:
        fairness_path = root / task / "fairness_gate.json"
        if not fairness_path.exists():
            missing.append(str(fairness_path))
        else:
            fairness_rows.append(_read_json(fairness_path))
        for method in METHODS:
            result_path = root / task / method / "run_result.json"
            if not result_path.exists():
                missing.append(str(result_path))
                continue
            result = _read_json(result_path)
            history = _history(result["diagnostics"])
            mechanism = _read_json(result["mechanism_metrics"])
            histories[(task, method)] = history
            mechanisms[(task, method)] = mechanism
            run = {
                "task": task,
                "method": method,
                "best_coef": float(result["best_coef"]),
                "best_avg_coef": float(result["best_avg_coef"]),
                "min_mse": float(result["min_mse"]),
                "min_avg_mse": float(result["min_avg_mse"]),
                "checkpoint_coef": float(result["checkpoint_coef"]),
                "checkpoint_mse": float(result["checkpoint_mse"]),
                "checkpoint_mae": float(result["checkpoint_mae"]),
                "checkpoint_signed_bias": float(
                    result["checkpoint_signed_bias"]
                ),
                "checkpoint_prediction_mean": float(
                    result["checkpoint_prediction_mean"]
                ),
                "checkpoint_prediction_std": float(
                    result["checkpoint_prediction_std"]
                ),
                "checkpoint_prediction_min": float(
                    result["checkpoint_prediction_min"]
                ),
                "checkpoint_prediction_max": float(
                    result["checkpoint_prediction_max"]
                ),
                "checkpoint_ground_truth_mean": float(
                    result["checkpoint_ground_truth_mean"]
                ),
                "checkpoint_ground_truth_std": float(
                    result["checkpoint_ground_truth_std"]
                ),
                "checkpoint_std_ratio": float(result["checkpoint_std_ratio"]),
                "checkpoint_score_collapse": bool(
                    result["checkpoint_score_collapse"]
                ),
                "epoch_count": len(history),
                "mean_train_time_seconds": _mean(
                    record["train_time"] for record in history
                ),
            }
            per_run.append(run)

    if missing:
        (output / "incomplete.json").write_text(
            json.dumps({"missing": missing}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("PCOCR_STAGE_A_INCOMPLETE")
        raise SystemExit(2)

    rows_by_key = {(row["task"], row["method"]): row for row in per_run}
    _write_csv(output / "stage_a_per_task.csv", per_run)
    _write_csv(output / "stage_a_best_avg.csv", [
        {key: row[key] for key in (
            "task", "method", "best_coef", "best_avg_coef",
            "min_mse", "min_avg_mse",
        )}
        for row in per_run
    ])
    _write_csv(output / "same_checkpoint_mse.csv", [
        {key: value for key, value in row.items() if key.startswith(
            "checkpoint_"
        ) or key in ("task", "method")}
        for row in per_run
    ])
    _write_csv(output / "collapse_summary.csv", [
        {
            "task": row["task"], "method": row["method"],
            "score_collapse": row["checkpoint_score_collapse"],
            "prediction_std": row["checkpoint_prediction_std"],
            "ground_truth_std": row["checkpoint_ground_truth_std"],
            "std_ratio": row["checkpoint_std_ratio"],
        }
        for row in per_run
    ])

    macro_rows = []
    for method in METHODS:
        selected = [rows_by_key[(task, method)] for task in TASKS]
        macro_rows.append({
            "method": method,
            "macro_best_coef": _mean(row["best_coef"] for row in selected),
            "macro_best_avg_coef": _mean(
                row["best_avg_coef"] for row in selected
            ),
            "macro_checkpoint_coef": _mean(
                row["checkpoint_coef"] for row in selected
            ),
            "macro_checkpoint_mse": _mean(
                row["checkpoint_mse"] for row in selected
            ),
            "macro_checkpoint_mae": _mean(
                row["checkpoint_mae"] for row in selected
            ),
            "macro_epoch_time_seconds": _mean(
                row["mean_train_time_seconds"] for row in selected
            ),
        })
    _write_csv(output / "stage_a_macro.csv", macro_rows)

    comparisons = []
    for left, right in (
        ("pcocr", "ordered"), ("pcocr", "npair"),
        ("pcocr", "fixed"), ("fixed", "ordered"),
        ("fixed", "npair"), ("npair", "ordered"),
    ):
        comparisons.extend(_paired(rows_by_key, left, right))
    _write_csv(output / "stage_a_paired_differences.csv", comparisons)

    contrastive_history = []
    margin_history = []
    adaptation_rows = []
    for task in TASKS:
        for method in METHODS[1:]:
            history = histories[(task, method)]
            contrastive_values = []
            fallback_values = []
            d_values = []
            for record in history:
                components = record["components"]
                contrastive = _component(record, "ordinal_contrastive")
                fallback = _component(
                    record, "prototype_margin_fallback"
                )
                d_margin = _component(
                    record, "margin_difference_normalized"
                )
                contrastive_values.append(contrastive)
                fallback_values.append(fallback)
                d_values.append(d_margin)
                contrastive_history.append({
                    "task": task, "method": method,
                    "epoch": record["epoch"],
                    "contrastive_loss": contrastive,
                    "weighted_contrastive": _component(
                        record, "weighted_contrastive"
                    ),
                    "warmup": _component(record, "contrastive_warmup"),
                    "valid_anchor_ratio": _component(
                        record, "valid_anchor_ratio"
                    ),
                    "active_hinge_ratio": _component(
                        record, "active_hinge_ratio"
                    ),
                    "triplet_count": _component(record, "triplet_count"),
                    "empty_contrastive_batch": _component(
                        record, "empty_contrastive_batch"
                    ),
                })
                margin_row = {
                    "task": task, "method": method,
                    "epoch": record["epoch"],
                    "fallback": fallback,
                    "d_margin": d_margin,
                    "margin_min": _component(record, "margin_min"),
                    "margin_mean": _component(record, "margin_mean"),
                    "margin_max": _component(record, "margin_max"),
                    "prototype_position_span": _component(
                        record, "prototype_position_span"
                    ),
                }
                for key, value in components.items():
                    if key.startswith("prototype_position_") or key.startswith(
                        "prototype_gap_"
                    ) or key.startswith("prototype_margin_"):
                        margin_row[key] = value
                margin_history.append(margin_row)
            warmup_epochs = max(1, int(math.ceil(len(history) * 0.1)))
            post = fallback_values[warmup_epochs:]
            post_warmup_contrastive = contrastive_values[warmup_epochs:]
            adaptation_rows.append({
                "task": task, "method": method,
                "contrastive_early_to_late_reduction": _quarter_reduction(
                    post_warmup_contrastive
                ),
                "post_warmup_fallback_ratio": _mean(post),
                "mean_d_margin": _mean(d_values),
                "empty_batch_ratio": _mean(
                    _component(record, "empty_contrastive_batch")
                    for record in history
                ),
            })
    _write_csv(output / "contrastive_loss_history.csv", contrastive_history)
    _write_csv(output / "prototype_margin_history.csv", margin_history)
    _write_csv(output / "margin_adaptation.csv", adaptation_rows)

    geometry_rows = []
    grade_gap_rows = []
    for task in TASKS:
        for method in METHODS:
            metric = mechanisms[(task, method)]
            geometry_rows.append({
                "task": task, "method": method,
                "embedding_mean_dimension_std": metric[
                    "embedding_mean_dimension_std"
                ],
                "embedding_min_dimension_std": metric[
                    "embedding_min_dimension_std"
                ],
                "mean_off_diagonal_cosine": metric[
                    "mean_off_diagonal_cosine"
                ],
                "grade_gap_distance_spearman": metric[
                    "grade_gap_distance_spearman"
                ],
                "d_margin": metric["d_margin"],
                "prototype_margin_fallback": metric[
                    "prototype_margin_fallback"
                ],
            })
            grade_gap_rows.append({
                "task": task, "method": method,
                "same_grade_mean_similarity": metric[
                    "same_grade_mean_similarity"
                ],
                "gap1_mean_similarity": metric["gap1_mean_similarity"],
                "gap2_mean_similarity": metric["gap2_mean_similarity"],
                "gap3_mean_similarity": metric["gap3_mean_similarity"],
            })
    _write_csv(output / "embedding_geometry.csv", geometry_rows)
    _write_csv(output / "grade_gap_similarity.csv", grade_gap_rows)

    fairness_table = []
    for row in fairness_rows:
        fairness_table.append({
            "task": row["task"],
            **{key: value for key, value in row.items()
               if key.endswith("_equal")},
            "passed": row["passed"],
        })
    _write_csv(output / "fairness_report.csv", fairness_table)
    fairness_pass = all(row["passed"] for row in fairness_rows)

    pc_ordered = _paired(rows_by_key, "pcocr", "ordered")
    pc_npair = _paired(rows_by_key, "pcocr", "npair")
    pc_fixed = _paired(rows_by_key, "pcocr", "fixed")
    pc_mse = [row["relative_checkpoint_mse"] for row in pc_ordered]
    performance_gates = {
        "macro_best_vs_ordered_ge_0p3": (
            _macro_delta(pc_ordered, "delta_best_coef") >= 0.3
        ),
        "macro_avg_vs_ordered_ge_0p2": (
            _macro_delta(pc_ordered, "delta_best_avg_coef") >= 0.2
        ),
        "four_tasks_best_nondecline_vs_ordered": (
            _count_nondecline(pc_ordered, "delta_best_coef") >= 4
        ),
        "four_tasks_avg_nondecline_vs_ordered": (
            _count_nondecline(pc_ordered, "delta_best_avg_coef") >= 4
        ),
        "median_vs_ordered_nonnegative_both": (
            _median(row["delta_best_coef"] for row in pc_ordered) >= 0
            and _median(row["delta_best_avg_coef"] for row in pc_ordered) >= 0
        ),
        "macro_best_vs_npair_ge_0p2": (
            _macro_delta(pc_npair, "delta_best_coef") >= 0.2
        ),
        "macro_avg_vs_npair_ge_0p1": (
            _macro_delta(pc_npair, "delta_best_avg_coef") >= 0.1
        ),
        "three_tasks_best_nondecline_vs_npair": (
            _count_nondecline(pc_npair, "delta_best_coef") >= 3
        ),
        "three_tasks_avg_nondecline_vs_npair": (
            _count_nondecline(pc_npair, "delta_best_avg_coef") >= 3
        ),
        "macro_best_vs_fixed_ge_0p2": (
            _macro_delta(pc_fixed, "delta_best_coef") >= 0.2
        ),
        "macro_avg_vs_fixed_ge_0p1": (
            _macro_delta(pc_fixed, "delta_best_avg_coef") >= 0.1
        ),
        "three_tasks_best_nondecline_vs_fixed": (
            _count_nondecline(pc_fixed, "delta_best_coef") >= 3
        ),
        "three_tasks_avg_nondecline_vs_fixed": (
            _count_nondecline(pc_fixed, "delta_best_avg_coef") >= 3
        ),
        "median_vs_fixed_nonnegative_both": (
            _median(row["delta_best_coef"] for row in pc_fixed) >= 0
            and _median(row["delta_best_avg_coef"] for row in pc_fixed) >= 0
        ),
        "macro_mse_not_worse_2pct": _mean(pc_mse) <= 0.02,
        "four_tasks_mse_not_worse_5pct": sum(value <= 0.05 for value in pc_mse) >= 4,
        "no_new_score_collapse": not any(
            row["new_score_collapse"] for row in pc_ordered
        ),
        "leave_largest_gain_out_nonnegative": (
            _leave_one_out_nonnegative(pc_ordered, "delta_best_coef")
            and _leave_one_out_nonnegative(
                pc_ordered, "delta_best_avg_coef"
            )
        ),
        "fairness_hashes_pass": fairness_pass,
    }
    performance_pass = all(performance_gates.values())
    performance = {
        "passed": performance_pass,
        "gates": performance_gates,
        "observed": {
            "macro_best_vs_ordered": _macro_delta(
                pc_ordered, "delta_best_coef"
            ),
            "macro_avg_vs_ordered": _macro_delta(
                pc_ordered, "delta_best_avg_coef"
            ),
            "macro_best_vs_npair": _macro_delta(
                pc_npair, "delta_best_coef"
            ),
            "macro_avg_vs_npair": _macro_delta(
                pc_npair, "delta_best_avg_coef"
            ),
            "macro_best_vs_fixed": _macro_delta(
                pc_fixed, "delta_best_coef"
            ),
            "macro_avg_vs_fixed": _macro_delta(
                pc_fixed, "delta_best_avg_coef"
            ),
            "macro_relative_checkpoint_mse_vs_ordered": _mean(pc_mse),
        },
    }
    (output / "performance_gate.json").write_text(
        json.dumps(performance, indent=2) + "\n", encoding="utf-8"
    )

    pc_adaptation = {
        row["task"]: row for row in adaptation_rows
        if row["method"] == "pcocr"
    }
    pc_geometry = {
        row["task"]: row for row in geometry_rows
        if row["method"] == "pcocr"
    }
    pc_gap = {
        row["task"]: row for row in grade_gap_rows
        if row["method"] == "pcocr"
    }
    macro_similarity = {
        key: _mean(pc_gap[task][key] for task in TASKS)
        for key in (
            "same_grade_mean_similarity", "gap1_mean_similarity",
            "gap2_mean_similarity", "gap3_mean_similarity",
        )
    }
    mechanism_gates = {
        "fallback_each_task_le_5pct": all(
            pc_adaptation[task]["post_warmup_fallback_ratio"] <= 0.05
            for task in TASKS
        ),
        "mean_d_margin_ge_0p05": _mean(
            pc_geometry[task]["d_margin"] for task in TASKS
        ) >= 0.05,
        "four_tasks_d_margin_ge_0p03": sum(
            pc_geometry[task]["d_margin"] >= 0.03 for task in TASKS
        ) >= 4,
        "four_tasks_contrastive_reduction_ge_15pct": sum(
            pc_adaptation[task][
                "contrastive_early_to_late_reduction"
            ] >= 0.15 for task in TASKS
        ) >= 4,
        "five_tasks_embedding_noncollapse": sum(
            pc_geometry[task]["embedding_mean_dimension_std"] > 1e-3
            and pc_geometry[task]["mean_off_diagonal_cosine"] < 0.95
            for task in TASKS
        ) >= 5,
        "mean_grade_gap_spearman_ge_0p3": _mean(
            pc_geometry[task]["grade_gap_distance_spearman"]
            for task in TASKS
        ) >= 0.3,
        "four_tasks_positive_grade_gap_spearman": sum(
            pc_geometry[task]["grade_gap_distance_spearman"] > 0
            for task in TASKS
        ) >= 4,
        "macro_similarity_strictly_ordered": (
            macro_similarity["same_grade_mean_similarity"]
            > macro_similarity["gap1_mean_similarity"]
            > macro_similarity["gap2_mean_similarity"]
            > macro_similarity["gap3_mean_similarity"]
        ),
    }
    mechanism_pass = all(mechanism_gates.values())
    mechanism = {
        "passed": mechanism_pass,
        "gates": mechanism_gates,
        "observed": {
            "mean_d_margin": _mean(
                pc_geometry[task]["d_margin"] for task in TASKS
            ),
            "mean_grade_gap_distance_spearman": _mean(
                pc_geometry[task]["grade_gap_distance_spearman"]
                for task in TASKS
            ),
            **macro_similarity,
        },
    }
    (output / "mechanism_gate.json").write_text(
        json.dumps(mechanism, indent=2) + "\n", encoding="utf-8"
    )

    fixed_ordered = _paired(rows_by_key, "fixed", "ordered")
    fixed_npair = _paired(rows_by_key, "fixed", "npair")
    npair_ordered = _paired(rows_by_key, "npair", "ordered")
    if performance_pass and mechanism_pass:
        decision = "PCOCR_SEED0_PASS"
        next_step = "Run the frozen seed-1/2 replication only after review."
    elif (
        _macro_delta(fixed_ordered, "delta_best_coef") >= 0.3
        and _macro_delta(fixed_npair, "delta_best_coef") >= 0.2
    ):
        decision = "FIXED_ORDINAL_CONTRASTIVE_SIGNAL_ONLY"
        next_step = "Stop prototype calibration; retain fixed ordinal contrastive evidence."
    elif (
        _macro_delta(npair_ordered, "delta_best_coef") >= 0.3
        and _macro_delta(pc_npair, "delta_best_coef") < 0.2
        and _macro_delta(fixed_npair, "delta_best_coef") < 0.2
    ):
        decision = "NPAIR_CONTRASTIVE_SIGNAL_ONLY"
        next_step = "Stop ordinal margins; retain only generic supervised contrastive evidence."
    else:
        decision = "PCOCR_SCREEN_FAIL"
        next_step = "Stop PC-OCR and all contrastive-margin variants."
    final = {
        "decision": decision,
        "performance_pass": performance_pass,
        "mechanism_pass": mechanism_pass,
        "next_step": next_step,
        "seed1_seed2_started": False,
    }
    (output / "final_decision.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )

    profile_ratio = (
        next(row for row in macro_rows if row["method"] == "pcocr")[
            "macro_epoch_time_seconds"
        ]
        / max(next(
            row for row in macro_rows if row["method"] == "ordered"
        )["macro_epoch_time_seconds"], 1e-12)
    )
    if profile_ratio > 1.5:
        (output / "performance_profile.md").write_text(
            "# PC-OCR performance profile\n\n"
            f"PC-OCR/Ordered mean epoch-time ratio: {profile_ratio:.3f}.\n\n"
            "The implementation reuses one forward pass; the extra cost comes "
            "from the in-batch pairwise similarity matrix and diagnostics.\n",
            encoding="utf-8",
        )

    coverage_path = output / "pair_coverage_gate.json"
    coverage = _read_json(coverage_path) if coverage_path.exists() else {}
    ordered_noncollapse = all(
        not rows_by_key[(task, "ordered")]["checkpoint_score_collapse"]
        for task in TASKS
    )
    pc_bias = _mean(
        abs(rows_by_key[(task, "pcocr")]["checkpoint_signed_bias"])
        for task in TASKS
    )
    answers = [
        "# PC-OCR Stage A final decision",
        "",
        f"Decision: `{decision}`.",
        "",
        f"Performance gate: **{'PASS' if performance_pass else 'FAIL'}**.",
        f"Mechanism gate: **{'PASS' if mechanism_pass else 'FAIL'}**.",
        "",
        "## Required conclusions",
        "",
        "1. Legacy batch pair coverage: "
        f"{'PASS' if coverage.get('passed') else 'UNAVAILABLE/FAIL'}; "
        f"overall valid anchor={coverage.get('overall_valid_anchor_ratio')}.",
        f"2. N-Pair vs Ordered Macro Best: {_macro_delta(npair_ordered, 'delta_best_coef'):.3f} pp.",
        f"3. Fixed vs N-Pair Macro Best: {_macro_delta(fixed_npair, 'delta_best_coef'):.3f} pp.",
        f"4. PC-OCR vs Fixed Macro Best: {_macro_delta(pc_fixed, 'delta_best_coef'):.3f} pp.",
        f"5. PC-OCR vs Ordered Macro Best/Avg: {_macro_delta(pc_ordered, 'delta_best_coef'):.3f}/{_macro_delta(pc_ordered, 'delta_best_avg_coef'):.3f} pp.",
        "6. Majority-task coverage: "
        f"Best {_count_nondecline(pc_ordered, 'delta_best_coef')}/6, "
        f"Avg {_count_nondecline(pc_ordered, 'delta_best_avg_coef')}/6 non-decline.",
        "7. Single-task drive guard: "
        f"{performance_gates['leave_largest_gain_out_nonnegative']}.",
        "8. Best and Best Avg simultaneous gate: "
        f"{performance_gates['macro_best_vs_ordered_ge_0p3'] and performance_gates['macro_avg_vs_ordered_ge_0p2']}.",
        f"9. MSE relative change={_mean(pc_mse) * 100:.2f}%, mean |bias|={pc_bias:.6f}, new collapse={any(row['new_score_collapse'] for row in pc_ordered)}, Ordered initially noncollapsed={ordered_noncollapse}.",
        "10. Post-warm-up fallback gate: "
        f"{mechanism_gates['fallback_each_task_le_5pct']}.",
        f"11. Mean normalized prototype-vs-fixed margin difference: {mechanism['observed']['mean_d_margin']:.4f}.",
        "12. Contrastive optimization gate: "
        f"{mechanism_gates['four_tasks_contrastive_reduction_ge_15pct']}.",
        f"13. Grade-gap/cosine-distance Spearman={mechanism['observed']['mean_grade_gap_distance_spearman']:.4f}; similarity ordering={mechanism_gates['macro_similarity_strictly_ordered']}.",
        f"14. Test overhead: zero new parameters/FLOPs; training epoch-time ratio={profile_ratio:.3f}.",
        "15. PC-OCR is supported as a second technical design: "
        f"{decision == 'PCOCR_SEED0_PASS'}.",
        f"16. Registered next step: {next_step}",
        "",
        "Scientific rejection is a completed experiment, not a runtime failure.",
    ]
    (output / "final_decision.md").write_text(
        "\n".join(answers) + "\n", encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
