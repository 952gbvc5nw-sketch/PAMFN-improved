#!/usr/bin/env python3
"""Build the preregistered three-seed Norm-Cap CMSR decision."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from summarize_cmsr_normcap import (
    TASKS, fairness_rows, grouped, load_seed, paired, read_json, seed_gate,
    write_csv, write_json,
)


def load_seed0(path):
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in ("base", "pretrain_only", "norm_cap"):
                continue
            rows.append({
                "seed": 0, "task": row["task"], "method": row["method"],
                "best_coef": float(row["best_coef"]),
                "best_avg_coef": float(row["best_avg_coef"]),
                "mse_at_best_coef": float(row["mse_at_best_coef"]),
                "score_collapse": row["score_collapse"].lower() == "true",
            })
    expected = 3 * len(TASKS)
    if len(rows) != expected:
        raise ValueError(
            "seed0 report requires {} Base/Pretrain/Norm rows, got {}"
            .format(expected, len(rows))
        )
    return rows


def deltas(rows, method, reference):
    table = {(r["seed"], r["task"], r["method"]): r for r in rows}
    output = []
    for seed in (0, 1, 2):
        for task in TASKS:
            current = table[seed, task, method]
            baseline = table[seed, task, reference]
            output.append({
                "seed": seed, "task": task, "method": method,
                "reference": reference,
                "best_coef_delta": (
                    current["best_coef"] - baseline["best_coef"]
                ),
                "best_avg_coef_delta": (
                    current["best_avg_coef"] - baseline["best_avg_coef"]
                ),
                "mse_delta_fraction": (
                    (current["mse_at_best_coef"]
                     - baseline["mse_at_best_coef"])
                    / max(abs(baseline["mse_at_best_coef"]), 1e-12)
                ),
            })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed0_per_task", required=True)
    parser.add_argument("--seed1_root", required=True)
    parser.add_argument("--seed2_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    seed0 = load_seed0(args.seed0_per_task)
    seed1_all = load_seed(args.seed1_root, 1)
    seed2_all = load_seed(args.seed2_root, 2)
    seed1_gate = seed_gate(seed1_all, fairness_rows(seed1_all))
    seed2_gate = seed_gate(seed2_all, fairness_rows(seed2_all))
    selected = {"base", "pretrain_only", "norm_cap"}
    rows = seed0 + [
        row for row in seed1_all + seed2_all if row["method"] in selected
    ]
    vs_base = deltas(rows, "norm_cap", "base")
    vs_pretrain = deltas(rows, "norm_cap", "pretrain_only")
    best_base = np.asarray([r["best_coef_delta"] for r in vs_base])
    avg_base = np.asarray([r["best_avg_coef_delta"] for r in vs_base])
    best_pre = np.asarray([r["best_coef_delta"] for r in vs_pretrain])
    avg_pre = np.asarray([r["best_avg_coef_delta"] for r in vs_pretrain])
    table = {(r["seed"], r["task"], r["method"]): r for r in rows}
    leave_max = []
    for seed in (0, 1, 2):
        values = np.asarray([
            table[seed, task, "norm_cap"]["best_coef"]
            - table[seed, task, "base"]["best_coef"] for task in TASKS
        ])
        leave_max.append(float((values.sum() - values.max()) / 5.0))
    fisv = [r["best_coef_delta"] for r in vs_base
            if r["task"] in ("TES", "PCS")]
    rg = [r["best_coef_delta"] for r in vs_base
          if r["task"] not in ("TES", "PCS")]
    base_mse = np.mean([
        r["mse_at_best_coef"] for r in rows if r["method"] == "base"
    ])
    norm_mse = np.mean([
        r["mse_at_best_coef"] for r in rows if r["method"] == "norm_cap"
    ])
    no_new_collapse = all(
        not table[seed, task, "norm_cap"]["score_collapse"]
        or table[seed, task, "base"]["score_collapse"]
        for seed in (0, 1, 2) for task in TASKS
    )
    core_checks = {
        "vs_base_mean_best_0p5": float(best_base.mean()) >= 0.5,
        "vs_base_mean_best_avg_0p3": float(avg_base.mean()) >= 0.3,
        "vs_base_best_wins_12_of_18": int(np.sum(best_base >= 0)) >= 12,
        "vs_base_avg_wins_11_of_18": int(np.sum(avg_base >= 0)) >= 11,
        "vs_base_best_median_nonnegative": np.median(best_base) >= 0,
        "vs_base_avg_median_nonnegative": np.median(avg_base) >= 0,
        "fisv_mean_best_nonnegative": float(np.mean(fisv)) >= 0,
        "rg_mean_best_nonnegative": float(np.mean(rg)) >= 0,
        "vs_pretrain_mean_best_0p2": float(best_pre.mean()) >= 0.2,
        "vs_pretrain_mean_best_avg_0p3": float(avg_pre.mean()) >= 0.3,
        "vs_pretrain_avg_wins_10_of_18": int(np.sum(avg_pre >= 0)) >= 10,
        "leave_max_out_mean_nonnegative": float(np.mean(leave_max)) >= 0,
        "mse_worsening_at_most_2pct": norm_mse <= 1.02 * base_mse,
        "no_new_score_collapse": no_new_collapse,
    }

    forward_rows = []
    for seed, current_rows in ((1, seed1_all), (2, seed2_all)):
        for row in paired(current_rows, "norm_cap", "static_matched"):
            dynamic = grouped(current_rows)[row["task"], "norm_cap"]
            forward_rows.append({
                **row,
                "static_deviation_over_20pct_rate": dynamic[
                    "static_deviation_over_20pct_rate"
                ],
            })
    static_best = np.asarray([
        r["best_coef_delta"] for r in forward_rows
    ])
    static_avg = np.asarray([
        r["best_avg_coef_delta"] for r in forward_rows
    ])
    dynamic_checks = {
        "vs_static_mean_best_0p2": float(static_best.mean()) >= 0.2,
        "vs_static_mean_best_avg_0p1": float(static_avg.mean()) >= 0.1,
        "vs_static_best_wins_7_of_12": int(np.sum(static_best >= 0)) >= 7,
        "vs_static_avg_wins_6_of_12": int(np.sum(static_avg >= 0)) >= 6,
        "vs_static_best_median_nonnegative": np.median(static_best) >= 0,
        "vs_static_avg_median_nonnegative": np.median(static_avg) >= 0,
        "dynamic_scale_changes_10pct_batches": float(np.mean([
            r["static_deviation_over_20pct_rate"] for r in forward_rows
        ])) >= 0.10,
    }
    core_pass = all(core_checks.values())
    dynamic_pass = all(dynamic_checks.values())
    if core_pass and dynamic_pass:
        decision = "NORMCAP_CMSR_MULTI_SEED_PASS"
    elif core_pass:
        decision = "STATIC_WEIGHT_EXPLAINS_NORMCAP"
    else:
        decision = "NORMCAP_CMSR_MULTI_SEED_FAIL"

    per_task_rows = sorted(
        rows, key=lambda r: (r["seed"], TASKS.index(r["task"]), r["method"])
    )
    macro_rows = []
    for seed in (0, 1, 2):
        for method in ("base", "pretrain_only", "norm_cap"):
            chosen = [r for r in rows
                      if r["seed"] == seed and r["method"] == method]
            macro_rows.append({
                "seed": seed, "method": method,
                "best_coef_macro": np.mean([r["best_coef"] for r in chosen]),
                "best_avg_coef_macro": np.mean([
                    r["best_avg_coef"] for r in chosen
                ]),
                "mse_macro": np.mean([
                    r["mse_at_best_coef"] for r in chosen
                ]),
            })
    collapse_rows = [{
        "seed": seed, "task": task,
        "base_collapse": table[seed, task, "base"]["score_collapse"],
        "norm_cap_collapse": table[seed, task, "norm_cap"]["score_collapse"],
        "new_collapse": (
            table[seed, task, "norm_cap"]["score_collapse"]
            and not table[seed, task, "base"]["score_collapse"]
        ),
    } for seed in (0, 1, 2) for task in TASKS]
    write_csv(output / "three_seed_per_task.csv", per_task_rows)
    write_csv(output / "three_seed_macro.csv", macro_rows)
    write_csv(output / "three_seed_paired_runs.csv", vs_base + vs_pretrain)
    write_csv(output / "three_seed_leave_max_out.csv", [
        {"seed": seed, "leave_max_out_best_delta": value}
        for seed, value in enumerate(leave_max)
    ])
    write_csv(output / "static_vs_dynamic_forward_validation.csv", forward_rows)
    write_csv(output / "collapse_summary.csv", collapse_rows)
    write_csv(output / "cost_comparison.csv", [{
        "method": method,
        "mean_elapsed_seconds": np.mean([
            read_json(Path(root) / method / task / "stage_c_result.json")[
                "elapsed_seconds"
            ]
            for root in (Path(args.seed1_root), Path(args.seed2_root))
            for task in TASKS
        ]),
    } for method in ("static_matched", "norm_cap")])
    gate = {
        "decision": decision, "core_checks": core_checks,
        "dynamic_vs_static_checks": dynamic_checks,
        "metrics": {
            "mean_best_vs_base": float(best_base.mean()),
            "mean_best_avg_vs_base": float(avg_base.mean()),
            "mean_best_vs_pretrain": float(best_pre.mean()),
            "mean_best_avg_vs_pretrain": float(avg_pre.mean()),
            "mean_best_vs_static_seed1_2": float(static_best.mean()),
            "mean_best_avg_vs_static_seed1_2": float(static_avg.mean()),
        },
    }
    write_json(output / "final_gate.json", gate)
    lines = [
        "# Norm-Capped CMSR final decision", "", "`{}`".format(decision),
        "", "## Required research answers", "",
        "1. Seed1 reproduction: {}.".format(
            "PASS" if seed1_gate["passed"] else "FAIL"
        ),
        "2. Seed2 reproduction: {}.".format(
            "PASS" if seed2_gate["passed"] else "FAIL"
        ),
        "3. Best/Best Avg stability: mean deltas vs Base are "
        "{:+.3f}/{:+.3f} pp.".format(best_base.mean(), avg_base.mean()),
        "4. Task coverage: Best/Best Avg wins are {}/18 and {}/18.".format(
            int(np.sum(best_base >= 0)), int(np.sum(avg_base >= 0))
        ),
        "5. Single-task dependence: mean leave-max-out Best delta is "
        "{:+.3f} pp.".format(np.mean(leave_max)),
        "6. Domain coverage: FIS-V/RG Best deltas are {:+.3f}/{:+.3f} pp."
        .format(np.mean(fisv), np.mean(rg)),
        "7. Versus Pretrain-only: Best/Best Avg deltas are "
        "{:+.3f}/{:+.3f} pp.".format(best_pre.mean(), avg_pre.mean()),
        "8. Versus Static-Matched (seed1/2): Best/Best Avg deltas are "
        "{:+.3f}/{:+.3f} pp.".format(static_best.mean(), static_avg.mean()),
        "9. Dynamic scaling changed by >20% on {:.1f}% of batches."
        .format(100 * np.mean([
            r["static_deviation_over_20pct_rate"] for r in forward_rows
        ])),
        "10. MSE/collapse gate: {}/{}.".format(
            "PASS" if core_checks["mse_worsening_at_most_2pct"] else "FAIL",
            "PASS" if no_new_collapse else "FAIL",
        ),
        "11. Supported explanation: {}.".format({
            "NORMCAP_CMSR_MULTI_SEED_PASS": "dynamic Norm Cap",
            "STATIC_WEIGHT_EXPLAINS_NORMCAP": "smaller fixed recovery weight",
            "NORMCAP_CMSR_MULTI_SEED_FAIL": "CMSR remains unstable",
        }[decision]),
        "12. Candidate second contribution: {}.".format(
            "YES" if decision == "NORMCAP_CMSR_MULTI_SEED_PASS" else "NO"
        ),
        "13. Ordered combination recommendation: {}.".format(
            "plan only; wait for user confirmation"
            if decision == "NORMCAP_CMSR_MULTI_SEED_PASS"
            else "do not combine"
        ),
        "", "## Core three-seed checks", "",
    ] + [
        "- {}: {}".format(k, "PASS" if v else "FAIL")
        for k, v in core_checks.items()
    ] + ["", "## Dynamic versus Static-Matched", ""] + [
        "- {}: {}".format(k, "PASS" if v else "FAIL")
        for k, v in dynamic_checks.items()
    ]
    (output / "final_decision.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
