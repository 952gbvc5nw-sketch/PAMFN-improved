#!/usr/bin/env python3
"""Apply frozen seed and multi-seed gates to Norm-Capped CMSR."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "pretrain_only", "static_matched", "norm_cap")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2) + "\n", encoding="utf-8"
    )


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


def load_seed(root, seed):
    rows = []
    for method in METHODS:
        for task in TASKS:
            path = Path(root) / method / task / "stage_c_result.json"
            if not path.exists():
                raise FileNotFoundError(str(path))
            value = read_json(path)
            expected = {
                "task": task, "seed": int(seed), "mode": method,
                "evaluation_protocol": "legacy",
                "smoke_optimizer_steps": 0,
                "lambda_rec": 0.1,
                "recovery_gradient_cap": 0.5,
            }
            for field, target in expected.items():
                if value.get(field) != target:
                    raise ValueError(
                        "{} mismatch in {}: {} != {}".format(
                            field, path, value.get(field), target
                        )
                    )
            same = value["same_checkpoint"]
            rows.append({
                "seed": int(seed), "task": task, "method": method,
                "best_coef": float(value["best_coef"]),
                "best_avg_coef": float(value["best_avg_coef"]),
                "mse_at_best_coef": float(same["mse"]),
                "score_collapse": bool(same["score_collapse"]),
                "static_scale": value.get("static_scale"),
                "cap_scale_mean": float(value["cap_scale_mean"]),
                "effective_lambda_mean": float(
                    value["effective_lambda_mean"]
                ),
                "static_deviation_over_20pct_rate": float(
                    value["static_deviation_over_20pct_rate"]
                ),
                "initial_pamfn_hash": value["initial_pamfn_hash"],
                "pretrain_initial_pamfn_hash": value[
                    "pretrain_initial_pamfn_hash"
                ],
                "initial_score_head_hash": value[
                    "initial_score_head_hash"
                ],
                "pretrain_checkpoint_hash": value[
                    "pretrain_checkpoint_hash"
                ],
                "pretrain_mask_trace_hash": value[
                    "pretrain_mask_trace_hash"
                ],
                "fairness_reference_hash": value[
                    "fairness_reference_hash"
                ],
                "train_order_hash": value["supervised_train_order_hash"],
                "crop_trace_hash": value["supervised_crop_trace_hash"],
                "score_rng_trace_hash": value[
                    "supervised_score_rng_trace_hash"
                ],
                "mask_trace_hash": value.get(
                    "supervised_recovery_mask_trace_hash"
                ),
                "recovery_forward_count": int(
                    value["recovery_forward_count"]
                ),
                "checkpoint_reload_difference": float(
                    value["checkpoint_reload_max_metric_difference"]
                ),
                "checkpoint_state_difference": float(
                    value["checkpoint_reload_state_max_abs_difference"]
                ),
            })
    return rows


def grouped(rows):
    return {(row["task"], row["method"]): row for row in rows}


def fairness_rows(rows):
    table = grouped(rows)
    output = []
    for task in TASKS:
        task_rows = [table[task, method] for method in METHODS]
        base = table[task, "base"]
        cmsr = [table[task, method] for method in METHODS[1:]]
        checks = {
            "pretrain_initial_hash_same": len({
                row["pretrain_initial_pamfn_hash"] for row in task_rows
            }) == 1,
            "score_head_hash_same": len({
                row["initial_score_head_hash"] for row in task_rows
            }) == 1,
            "train_order_same": len({
                row["train_order_hash"] for row in task_rows
            }) == 1,
            "crop_trace_same": len({
                row["crop_trace_hash"] for row in task_rows
            }) == 1,
            "score_forward_rng_same": len({
                row["score_rng_trace_hash"] for row in task_rows
            }) == 1,
            "fairness_rng_same": all(
                row["fairness_reference_hash"]
                == base["fairness_reference_hash"] for row in cmsr
            ),
            "cmsr_pretrain_same": len({
                row["pretrain_checkpoint_hash"] for row in cmsr
            }) == 1,
            "cmsr_supervised_init_same": len({
                row["initial_pamfn_hash"] for row in cmsr
            }) == 1,
            "static_dynamic_mask_same": (
                table[task, "static_matched"]["mask_trace_hash"]
                == table[task, "norm_cap"]["mask_trace_hash"]
            ),
            "base_no_recovery_forward": (
                base["recovery_forward_count"] == 0
            ),
            "pretrain_no_recovery_forward": (
                table[task, "pretrain_only"]["recovery_forward_count"] == 0
            ),
            "checkpoint_reload_exact": all(
                row["checkpoint_reload_difference"] <= 1e-6
                and row["checkpoint_state_difference"] == 0.0
                for row in task_rows
            ),
        }
        output.append({
            "task": task, **checks,
            "passed": all(checks.values()),
        })
    return output


def macro_rows(rows):
    output = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        output.append({
            "seed": selected[0]["seed"], "method": method,
            "best_coef_macro": float(np.mean([
                row["best_coef"] for row in selected
            ])),
            "best_avg_coef_macro": float(np.mean([
                row["best_avg_coef"] for row in selected
            ])),
            "mse_macro": float(np.mean([
                row["mse_at_best_coef"] for row in selected
            ])),
        })
    return output


def paired(rows, method, reference):
    table = grouped(rows)
    values = []
    for task in TASKS:
        current = table[task, method]
        baseline = table[task, reference]
        values.append({
            "seed": current["seed"], "task": task,
            "method": method, "reference": reference,
            "best_coef_delta": current["best_coef"] - baseline["best_coef"],
            "best_avg_coef_delta": (
                current["best_avg_coef"] - baseline["best_avg_coef"]
            ),
            "mse_delta_fraction": (
                (current["mse_at_best_coef"] - baseline["mse_at_best_coef"])
                / max(abs(baseline["mse_at_best_coef"]), 1e-12)
            ),
        })
    return values


def seed_gate(rows, fairness):
    norm_base = paired(rows, "norm_cap", "base")
    norm_pretrain = paired(rows, "norm_cap", "pretrain_only")
    norm_static = paired(rows, "norm_cap", "static_matched")
    macro = {row["method"]: row for row in macro_rows(rows)}
    best_base = np.asarray([row["best_coef_delta"] for row in norm_base])
    avg_base = np.asarray([row["best_avg_coef_delta"] for row in norm_base])
    best_pre = np.asarray([row["best_coef_delta"] for row in norm_pretrain])
    avg_pre = np.asarray([row["best_avg_coef_delta"] for row in norm_pretrain])
    best_static = np.asarray([row["best_coef_delta"] for row in norm_static])
    avg_static = np.asarray([
        row["best_avg_coef_delta"] for row in norm_static
    ])
    mse_base = np.asarray([
        row["mse_delta_fraction"] for row in norm_base
    ])
    leave_max = float((best_base.sum() - best_base.max()) / 5.0)
    table = grouped(rows)
    checks = {
        "fairness_all_tasks": all(row["passed"] for row in fairness),
        "vs_base_coef_macro_0p5": float(best_base.mean()) >= 0.5,
        "vs_base_avg_macro_0p3": float(avg_base.mean()) >= 0.3,
        "vs_base_coef_4_of_6": int(np.sum(best_base >= 0)) >= 4,
        "vs_base_avg_4_of_6": int(np.sum(avg_base >= 0)) >= 4,
        "vs_base_coef_median_nonnegative": float(np.median(best_base)) >= 0,
        "vs_base_avg_median_nonnegative": float(np.median(avg_base)) >= 0,
        "vs_pretrain_coef_macro_0p2": float(best_pre.mean()) >= 0.2,
        "vs_pretrain_avg_macro_0p3": float(avg_pre.mean()) >= 0.3,
        "vs_pretrain_avg_4_of_6": int(np.sum(avg_pre >= 0)) >= 4,
        "vs_static_coef_macro_0p2": float(best_static.mean()) >= 0.2,
        "vs_static_avg_macro_0p1": float(avg_static.mean()) >= 0.1,
        "vs_static_coef_3_of_6": int(np.sum(best_static >= 0)) >= 3,
        "vs_static_avg_3_of_6": int(np.sum(avg_static >= 0)) >= 3,
        "vs_static_coef_median_nonnegative": (
            float(np.median(best_static)) >= 0
        ),
        "vs_static_avg_median_nonnegative": (
            float(np.median(avg_static)) >= 0
        ),
        "mse_nonworse_4_of_6": int(np.sum(mse_base <= 0)) >= 4,
        "mse_median_worsening_at_most_2pct": (
            float(np.median(mse_base)) <= 0.02
        ),
        "no_new_score_collapse": all(
            not table[task, "norm_cap"]["score_collapse"]
            or table[task, "base"]["score_collapse"] for task in TASKS
        ),
        "leave_max_out_nonnegative": leave_max >= 0,
        "dynamic_scale_changes": float(np.mean([
            table[task, "norm_cap"]["static_deviation_over_20pct_rate"]
            for task in TASKS
        ])) >= 0.10,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "macro_deltas": {
            "vs_base_best": float(best_base.mean()),
            "vs_base_best_avg": float(avg_base.mean()),
            "vs_pretrain_best": float(best_pre.mean()),
            "vs_pretrain_best_avg": float(avg_pre.mean()),
            "vs_static_best": float(best_static.mean()),
            "vs_static_best_avg": float(avg_static.mean()),
            "leave_max_out_vs_base": leave_max,
            "mse_relative_change_median": float(np.median(mse_base)),
            "mse_nonworse_task_count": int(np.sum(mse_base <= 0)),
            "macro_mse_norm_cap": float(macro["norm_cap"]["mse_macro"]),
            "macro_mse_base": float(macro["base"]["mse_macro"]),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = load_seed(args.root, args.seed)
    fairness = fairness_rows(rows)
    macros = macro_rows(rows)
    pairs = []
    for reference in ("base", "pretrain_only", "static_matched"):
        pairs.extend(paired(rows, "norm_cap", reference))
    gate = seed_gate(rows, fairness)
    decision = (
        "NORMCAP_CMSR_SEED{}_PASS".format(args.seed)
        if gate["passed"] else "NORMCAP_CMSR_SEED{}_FAIL".format(args.seed)
    )
    gate["decision"] = decision

    prefix = "seed{}".format(args.seed)
    write_csv(output / (prefix + "_fairness.csv"), fairness)
    write_csv(output / (prefix + "_per_task.csv"), rows)
    write_csv(output / (prefix + "_macro.csv"), macros)
    write_csv(output / (prefix + "_paired_differences.csv"), pairs)
    write_csv(output / (prefix + "_mse_robustness.csv"), [{
        "seed": row["seed"],
        "task": row["task"],
        "mse_delta_fraction": row["mse_delta_fraction"],
        "mse_nonworse": row["mse_delta_fraction"] <= 0,
        "mse_within_2pct": row["mse_delta_fraction"] <= 0.02,
    } for row in paired(rows, "norm_cap", "base")])
    write_csv(output / (prefix + "_effective_lambda.csv"), [{
        "seed": row["seed"], "task": row["task"],
        "method": row["method"], "static_scale": row["static_scale"],
        "cap_scale_mean": row["cap_scale_mean"],
        "effective_lambda_mean": row["effective_lambda_mean"],
        "static_deviation_over_20pct_rate": row[
            "static_deviation_over_20pct_rate"
        ],
    } for row in rows if row["method"] in (
        "static_matched", "norm_cap"
    )])
    write_json(output / (prefix + "_gate.json"), gate)
    lines = [
        "# Norm-Capped CMSR seed {} decision".format(args.seed), "",
        "`{}`".format(decision), "", "## Frozen gate checks", "",
    ] + [
        "- {}: {}".format(name, "PASS" if passed else "FAIL")
        for name, passed in gate["checks"].items()
    ]
    (output / (prefix + "_decision.md")).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
