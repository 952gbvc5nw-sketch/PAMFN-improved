#!/usr/bin/env python3
"""Summarize the three-seed Ordered x CMSR factorial experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "ordered", "cmsr", "ordered_cmsr")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def summarize(root, output, seeds):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []
    for seed in seeds:
        for task in TASKS:
            task_root = root / "seed{}".format(seed) / task
            factorial_path = task_root / "factorial_result.json"
            paths = {
                method: task_root / method / "stage_c_result.json"
                for method in METHODS
            }
            absent = [
                str(path) for path in [factorial_path] + list(paths.values())
                if not path.is_file()
            ]
            if absent:
                missing.append({
                    "seed": seed, "task": task, "missing": absent,
                })
                continue
            payloads = {method: read_json(path) for method, path in paths.items()}
            factorial = read_json(factorial_path)
            coefficients = {
                method: float(payloads[method]["best_coef"])
                for method in METHODS
            }
            averages = {
                method: float(payloads[method]["best_avg_coef"])
                for method in METHODS
            }
            mses = {
                method: float(payloads[method]["same_checkpoint"]["mse"])
                for method in METHODS
            }
            collapses = {
                method: bool(
                    payloads[method]["same_checkpoint"]["score_collapse"]
                )
                for method in METHODS
            }
            common_hashes = {
                payloads[method]["common_initial_pamfn_hash"]
                for method in METHODS
            }
            data_hashes = {
                payloads[method]["supervised_data_trace_hash"]
                for method in METHODS
            }
            if len(common_hashes) != 1 or len(data_hashes) != 1:
                raise RuntimeError(
                    "ORDERED_CMSR_SUMMARY_FAIRNESS_MISMATCH: {}/{}"
                    .format(task, seed)
                )
            interaction = (
                coefficients["ordered_cmsr"]
                - coefficients["ordered"]
                - coefficients["cmsr"]
                + coefficients["base"]
            )
            if abs(interaction - float(factorial["factorial_interaction"])) > 1e-8:
                raise RuntimeError(
                    "ORDERED_CMSR_INTERACTION_MISMATCH: {}/{}".format(
                        task, seed
                    )
                )
            rows.append({
                "seed": seed,
                "task": task,
                **{
                    "{}_best_coef".format(method): coefficients[method]
                    for method in METHODS
                },
                **{
                    "{}_best_avg_coef".format(method): averages[method]
                    for method in METHODS
                },
                **{
                    "{}_mse".format(method): mses[method]
                    for method in METHODS
                },
                "ordered_delta": coefficients["ordered"] - coefficients["base"],
                "cmsr_delta": coefficients["cmsr"] - coefficients["base"],
                "combined_delta": (
                    coefficients["ordered_cmsr"] - coefficients["base"]
                ),
                "combined_vs_ordered": (
                    coefficients["ordered_cmsr"] - coefficients["ordered"]
                ),
                "combined_vs_cmsr": (
                    coefficients["ordered_cmsr"] - coefficients["cmsr"]
                ),
                "combined_vs_best_single": (
                    coefficients["ordered_cmsr"]
                    - max(coefficients["ordered"], coefficients["cmsr"])
                ),
                "factorial_interaction": interaction,
                "combined_new_score_collapse": bool(
                    collapses["ordered_cmsr"] and not collapses["base"]
                ),
            })
    write_csv(output / "paired_by_task_seed.csv", rows)

    seed_rows = []
    for seed in seeds:
        current = [row for row in rows if row["seed"] == seed]
        if len(current) != len(TASKS):
            continue
        macro = {
            method: float(np.mean([
                row["{}_best_coef".format(method)] for row in current
            ]))
            for method in METHODS
        }
        seed_rows.append({
            "seed": seed,
            **{
                "{}_macro_best_coef".format(method): macro[method]
                for method in METHODS
            },
            "ordered_macro_delta": macro["ordered"] - macro["base"],
            "cmsr_macro_delta": macro["cmsr"] - macro["base"],
            "combined_macro_delta": (
                macro["ordered_cmsr"] - macro["base"]
            ),
            "combined_vs_best_single_macro": (
                macro["ordered_cmsr"]
                - max(macro["ordered"], macro["cmsr"])
            ),
            "factorial_interaction_macro": float(np.mean([
                row["factorial_interaction"] for row in current
            ])),
            "combined_vs_best_single_wins": int(sum(
                row["combined_vs_best_single"] > 0 for row in current
            )),
            "combined_new_score_collapse_tasks": int(sum(
                row["combined_new_score_collapse"] for row in current
            )),
        })
    write_csv(output / "seed_summary.csv", seed_rows)

    complete = not missing and len(seed_rows) == len(seeds)
    macro_advantages = [
        row["combined_vs_best_single_macro"] for row in seed_rows
    ]
    task_advantages = {
        task: float(np.mean([
            row["combined_vs_best_single"]
            for row in rows if row["task"] == task
        ]))
        for task in TASKS
        if len([row for row in rows if row["task"] == task]) == len(seeds)
    }
    passed = bool(
        complete
        and float(np.mean(macro_advantages)) >= 0.30
        and sum(value > 0 for value in macro_advantages) >= 2
        and sum(value >= 0 for value in task_advantages.values()) >= 4
        and sum(
            row["combined_new_score_collapse_tasks"] for row in seed_rows
        ) == 0
    )
    decision = (
        "ORDERED_CMSR_FACTORIAL_INCOMPLETE"
        if not complete else
        "ORDERED_CMSR_COMPLEMENTARITY_PASS"
        if passed else
        "ORDERED_CMSR_COMPLEMENTARITY_FAIL"
    )
    result = {
        "decision": decision,
        "complete": complete,
        "passed": passed,
        "seeds": list(seeds),
        "missing": missing,
        "seed_summary": seed_rows,
        "task_mean_combined_vs_best_single": task_advantages,
        "mean_combined_vs_best_single_macro": (
            float(np.mean(macro_advantages)) if macro_advantages else None
        ),
        "success_criteria": {
            "mean_macro_advantage_min_pp": 0.30,
            "positive_seed_count_min": 2,
            "nonnegative_task_count_min": 4,
            "new_score_collapse_count_max": 0,
        },
    }
    (output / "decision.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Ordered x CMSR factorial experiment",
        "",
        "Decision: `{}`".format(decision),
        "",
        "| Seed | Base | Ordered | CMSR | Ordered+CMSR | Combined-Base | Combined-best single | Interaction |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seed_rows:
        lines.append(
            "| {seed} | {base_macro_best_coef:.2f} | "
            "{ordered_macro_best_coef:.2f} | {cmsr_macro_best_coef:.2f} | "
            "{ordered_cmsr_macro_best_coef:.2f} | "
            "{combined_macro_delta:+.2f} | "
            "{combined_vs_best_single_macro:+.2f} | "
            "{factorial_interaction_macro:+.2f} |".format(**row)
        )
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
    args = parser.parse_args()
    summarize(args.root, args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
