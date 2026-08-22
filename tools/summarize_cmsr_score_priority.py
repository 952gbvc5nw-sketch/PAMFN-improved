#!/usr/bin/env python3
"""Apply the preregistered CMSR score-priority diagnostic/performance gates."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "pretrain_only", "joint", "pcgrad", "norm_cap", "spca")
MODALITIES = ("V", "F", "A")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    path = Path(path)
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


def _quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
    }


def _classification(fixed_final, fresh_final, modality_fresh):
    true_forgetting = (
        fresh_final >= 15.0
        and sum(value >= 10.0 for value in modality_fresh) >= 2
    )
    drift_only = fixed_final >= 15.0 and fresh_final <= 5.0
    if true_forgetting:
        return "TRUE_RECOVERY_INFORMATION_FORGETTING"
    if drift_only:
        return "RECOVERY_COORDINATE_DRIFT_ONLY"
    return "MIXED_DRIFT_AND_FORGETTING"


def summarize_diagnostic(args):
    root = Path(args.root)
    old_root = Path(args.old_transfer_root)
    output = Path(args.output_dir)
    frozen_gate = read_json(old_root / "diagnostic_gate.json")
    frozen_pass = frozen_gate.get("decision") == "CMSR_TRANSFER_DIAGNOSIS_PASS"
    fresh_rows = []
    material_batch_rows = []
    material_module_rows = []
    classification_rows = []

    fixed_by_task = {}
    fixed_lookup = {}
    old_retention = read_csv(old_root / "recovery_retention_per_task.csv")
    for row in old_retention:
        fixed_lookup[(
            row["task"], row["state"], row["target_modality"]
        )] = float(row["forget_percent"])
        if (
                row.get("state") == "supervised_final"
                and row.get("target_modality") == "overall"):
            fixed_by_task[row["task"]] = float(row["forget_percent"])

    for task in TASKS:
        split_payload = read_json(root / "fresh" / task / "reprobe_split.json")
        write_json(output / ("reprobe_split_" + task + ".json"), split_payload)
        fresh = read_csv(root / "fresh" / task / "fresh_decoder_reprobe.csv")
        for row in fresh:
            row["fixed_forget_percent"] = fixed_lookup[(
                task, row["state"], row["target_modality"]
            )]
        material = read_csv(
            root / "material" / task / "material_conflict_per_batch.csv"
        )
        modules = read_csv(
            root / "material" / task / "material_conflict_by_module.csv"
        )
        fresh_rows.extend(fresh)
        material_batch_rows.extend(material)
        material_module_rows.extend(modules)
        final = [
            row for row in fresh
            if row["state"] == "supervised_final"
        ]
        overall = next(
            float(row["fresh_forget_percent"])
            for row in final if row["target_modality"] == "overall"
        )
        modality_values = [
            float(next(
                row["fresh_forget_percent"] for row in final
                if row["target_modality"] == modality
            ))
            for modality in MODALITIES
        ]
        fixed = fixed_by_task[task]
        classification_rows.append({
            "task": task,
            "fixed_forget_final_percent": fixed,
            "fresh_forget_final_percent": overall,
            "fresh_rgb_percent": modality_values[0],
            "fresh_flow_percent": modality_values[1],
            "fresh_audio_percent": modality_values[2],
            "classification": _classification(
                fixed, overall, modality_values
            ),
        })

    macro_fixed = float(np.mean([
        row["fixed_forget_final_percent"] for row in classification_rows
    ]))
    macro_fresh = float(np.mean([
        row["fresh_forget_final_percent"] for row in classification_rows
    ]))
    macro_modalities = [
        float(np.mean([row[field] for row in classification_rows]))
        for field in ("fresh_rgb_percent", "fresh_flow_percent", "fresh_audio_percent")
    ]
    overall_classification = _classification(
        macro_fixed, macro_fresh, macro_modalities
    )

    final_batches = [
        row for row in material_batch_rows
        if row["state"] == "supervised_final"
    ]
    task_material = []
    for task in TASKS:
        selected = [row for row in final_batches if row["task"] == task]
        task_material.append({
            "task": task,
            "negative_sign_conflict_rate": float(np.mean([
                row["negative_sign_conflict"] == "True" for row in selected
            ])),
            "material_conflict_rate": float(np.mean([
                row["material_conflict"] == "True" for row in selected
            ])),
            **{
                "norm_ratio_" + key: value
                for key, value in _quantiles([
                    float(row["norm_ratio"]) for row in selected
                ]).items()
            },
            **{
                "harm_ratio_" + key: value
                for key, value in _quantiles([
                    float(row["harm_ratio"]) for row in selected
                ]).items()
            },
            **{
                "cosine_" + key: value
                for key, value in _quantiles([
                    float(row["cosine"]) for row in selected
                ]).items()
                if key in ("mean", "median", "q25", "q75")
            },
        })
    overall_material_rate = float(np.mean([
        row["material_conflict"] == "True" for row in final_batches
    ]))
    overall_norm_median = float(np.median([
        float(row["norm_ratio"]) for row in final_batches
    ]))
    directional_supported = (
        overall_material_rate >= 0.20
        and sum(row["material_conflict_rate"] >= 0.20 for row in task_material) >= 3
    )
    magnitude_supported = (
        overall_norm_median > 0.5
        and sum(row["norm_ratio_median"] > 0.5 for row in task_material) >= 4
    )

    module_summary = []
    final_modules = [
        row for row in material_module_rows
        if row["state"] == "supervised_final"
    ]
    for group in sorted(set(row["module_group"] for row in final_modules)):
        selected = [row for row in final_modules if row["module_group"] == group]
        module_summary.append({
            "module_group": group,
            "negative_sign_conflict_rate": float(np.mean([
                row["negative_sign_conflict"] == "True" for row in selected
            ])),
            "material_conflict_rate": float(np.mean([
                row["material_conflict"] == "True" for row in selected
            ])),
            **{
                "norm_ratio_" + key: value
                for key, value in _quantiles([
                    float(row["norm_ratio"]) for row in selected
                ]).items()
                if key in ("median", "q75", "q90")
            },
            **{
                "harm_ratio_" + key: value
                for key, value in _quantiles([
                    float(row["harm_ratio"]) for row in selected
                ]).items()
                if key in ("median", "q75", "q90")
            },
            **{
                "cosine_" + key: value
                for key, value in _quantiles([
                    float(row["cosine"]) for row in selected
                ]).items()
                if key in ("mean", "median", "q25", "q75")
            },
        })

    diagnostic_signal = (
        overall_classification in (
            "TRUE_RECOVERY_INFORMATION_FORGETTING",
            "MIXED_DRIFT_AND_FORGETTING",
        )
        or directional_supported
        or magnitude_supported
    )
    stage_c_allowed = bool(frozen_pass and diagnostic_signal)
    decision = (
        "CMSR_SCORE_PRIORITY_DIAGNOSTIC_PASS"
        if stage_c_allowed else "SPCA_HYPOTHESIS_NOT_SUPPORTED"
    )
    gate = {
        "decision": decision,
        "stage_c_allowed": stage_c_allowed,
        "frozen_representation_gate_passed": frozen_pass,
        "forgetting_classification": overall_classification,
        "macro_fixed_forget_final_percent": macro_fixed,
        "macro_fresh_forget_final_percent": macro_fresh,
        "fresh_to_fixed_forgetting_ratio": (
            macro_fresh / max(abs(macro_fixed), 1e-12)
        ),
        "fixed_minus_fresh_percentage_points": macro_fixed - macro_fresh,
        "macro_fresh_modality_forget_percent": dict(zip(
            MODALITIES, macro_modalities
        )),
        "directional_conflict_supported": directional_supported,
        "magnitude_imbalance_supported": magnitude_supported,
        "overall_material_conflict_rate": overall_material_rate,
        "overall_median_weighted_norm_ratio": overall_norm_median,
        "thresholds": {
            "true_forgetting_overall_percent": 15.0,
            "true_forgetting_modalities_percent": 10.0,
            "material_conflict_rate": 0.20,
            "weighted_norm_ratio": 0.5,
        },
    }
    write_csv(output / "fresh_decoder_reprobe.csv", fresh_rows)
    write_csv(output / "forgetting_classification.csv", classification_rows)
    write_csv(output / "material_conflict_per_batch.csv", material_batch_rows)
    write_csv(output / "material_conflict_per_task.csv", task_material)
    write_csv(output / "material_conflict_by_module.csv", module_summary)
    write_json(output / "forgetting_classification.json", {
        "overall": overall_classification,
        "rows": classification_rows,
    })
    write_json(output / "diagnostic_gate.json", gate)
    report = """# CMSR 真遗忘与实质梯度冲突诊断

结论：`{decision}`。

- Frozen CMSR 表征 Gate：`{frozen}`。
- 固定 decoder 的 Macro Final Forget：`{fixed:+.2f}%`。
- Fresh decoder 的 Macro Final Forget：`{fresh:+.2f}%`。
- 遗忘分类：`{classification}`。
- weighted recovery gradient（已乘 0.1）的整体 Material Conflict：`{material:.1f}%`。
- weighted NormRatio 中位数：`{norm:.3f}`。
- Directional Conflict Supported：`{directional}`。
- Magnitude Imbalance Supported：`{magnitude}`。
- Stage C 允许：`{allowed}`。

本报告只决定是否允许分量消融，不改变历史 `CMSR_SCREEN_FAIL`。
""".format(
        decision=decision,
        frozen=frozen_pass,
        fixed=macro_fixed,
        fresh=macro_fresh,
        classification=overall_classification,
        material=overall_material_rate * 100,
        norm=overall_norm_median,
        directional=directional_supported,
        magnitude=magnitude_supported,
        allowed=stage_c_allowed,
    )
    (output / "diagnostic_decision.md").write_text(report, encoding="utf-8")
    print(decision)


def fisher_mean(values):
    values = np.clip(np.asarray(values, dtype=np.float64) / 100.0,
                     -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))) * 100.0)


def _method_gate(candidate, base, pretrain):
    coef_base = [candidate[t]["best_coef"] - base[t]["best_coef"] for t in TASKS]
    avg_base = [candidate[t]["best_avg_coef"] - base[t]["best_avg_coef"] for t in TASKS]
    coef_pre = [candidate[t]["best_coef"] - pretrain[t]["best_coef"] for t in TASKS]
    avg_pre = [candidate[t]["best_avg_coef"] - pretrain[t]["best_avg_coef"] for t in TASKS]
    base_mse = np.mean([base[t]["mse"] for t in TASKS])
    candidate_mse = np.mean([candidate[t]["mse"] for t in TASKS])
    checks = {
        "vs_base_coef_macro_0p5": np.mean(coef_base) >= 0.5,
        "vs_base_avg_macro_0p3": np.mean(avg_base) >= 0.3,
        "vs_base_coef_4_of_6": sum(value >= 0 for value in coef_base) >= 4,
        "vs_base_avg_4_of_6": sum(value >= 0 for value in avg_base) >= 4,
        "vs_base_median_nonnegative": np.median(coef_base) >= 0,
        "vs_pretrain_coef_macro_0p2": np.mean(coef_pre) >= 0.2,
        "vs_pretrain_avg_macro_0p3": np.mean(avg_pre) >= 0.3,
        "vs_pretrain_avg_4_of_6": sum(value >= 0 for value in avg_pre) >= 4,
        "mse_worsening_at_most_2pct": candidate_mse <= 1.02 * base_mse,
        "no_new_severe_collapse": not any(
            candidate[t]["score_collapse"] and not base[t]["score_collapse"]
            for t in TASKS
        ),
        "leave_best_task_out_nonnegative": (
            np.mean(sorted(coef_base)[:-1]) >= 0
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": {name: bool(value) for name, value in checks.items()},
        "coef_vs_base": coef_base,
        "avg_vs_base": avg_base,
        "coef_vs_pretrain": coef_pre,
        "avg_vs_pretrain": avg_pre,
        "macro_mse": float(candidate_mse),
    }


def _component_gate(spca, comparator):
    coef = [spca[t]["best_coef"] - comparator[t]["best_coef"] for t in TASKS]
    avg = [spca[t]["best_avg_coef"] - comparator[t]["best_avg_coef"] for t in TASKS]
    checks = {
        "coef_macro_0p2": np.mean(coef) >= 0.2,
        "avg_macro_0p1": np.mean(avg) >= 0.1,
        "at_least_4_nondeclining": sum(
            c >= 0 and a >= 0 for c, a in zip(coef, avg)
        ) >= 4,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": {name: bool(value) for name, value in checks.items()},
        "coef_differences": coef,
        "avg_differences": avg,
    }


def summarize_stage_c(args):
    root = Path(args.root)
    stage_a = Path(args.stage_a_root)
    replay = Path(args.replay_root)
    old_transfer = Path(args.old_transfer_root)
    output = Path(args.output_dir)
    diagnostic = read_json(output / "diagnostic_gate.json")
    if not diagnostic.get("stage_c_allowed"):
        raise RuntimeError("CMSR_STAGE_C_REQUIRES_DIAGNOSTIC_PASS")

    data = {method: {} for method in METHODS}
    per_task = []
    for task in TASKS:
        replay_result = read_json(replay / task / "replay_result.json")
        if not replay_result.get("exact_replay"):
            raise RuntimeError("CMSR_STAGE_C_REPLAY_NOT_EXACT: " + task)
        for method, folder in (("base", "base"), ("pretrain_only", "cmsr")):
            result = read_json(stage_a / task / folder / "stage_a_result.json")
            data[method][task] = {
                "best_coef": float(result["best_coef"]),
                "best_avg_coef": float(result["best_avg_coef"]),
                "mse": float(result["same_checkpoint"]["mse"]),
                "score_collapse": bool(result["same_checkpoint"]["score_collapse"]),
                "result": result,
            }
        for method in STAGE_METHODS:
            result = read_json(root / method / task / "stage_c_result.json")
            if result.get("evaluation_protocol") != "legacy":
                raise RuntimeError("CMSR_STAGE_C_NON_LEGACY: " + task)
            data[method][task] = {
                "best_coef": float(result["best_coef"]),
                "best_avg_coef": float(result["best_avg_coef"]),
                "mse": float(result["same_checkpoint"]["mse"]),
                "score_collapse": bool(result["same_checkpoint"]["score_collapse"]),
                "result": result,
            }
        hashes = {
            data[method][task]["result"].get("initial_pamfn_hash")
            for method in STAGE_METHODS
        }
        if len(hashes) != 1:
            raise RuntimeError("CMSR_STAGE_C_INITIALIZATION_MISMATCH: " + task)
        trace_hashes = {
            data[method][task]["result"].get(
                "supervised_rolling_trace_hash"
            ) for method in STAGE_METHODS
        }
        if len(trace_hashes) != 1:
            raise RuntimeError("CMSR_STAGE_C_BATCH_MASK_TRACE_MISMATCH: " + task)
        pretrain_hashes = {
            data[method][task]["result"].get("pretrain_checkpoint_hash")
            for method in STAGE_METHODS
        }
        if len(pretrain_hashes) != 1:
            raise RuntimeError("CMSR_STAGE_C_PRETRAIN_MISMATCH: " + task)
        feature_hashes = {
            json.dumps(
                data[method][task]["result"].get("feature_hashes"),
                sort_keys=True,
            ) for method in STAGE_METHODS
        }
        if len(feature_hashes) != 1:
            raise RuntimeError("CMSR_STAGE_C_FEATURE_MISMATCH: " + task)
        for method in METHODS:
            row = data[method][task]
            per_task.append({
                "task": task,
                "method": method,
                "best_coef": row["best_coef"],
                "best_avg_coef": row["best_avg_coef"],
                "mse_at_best_coef": row["mse"],
                "score_collapse": row["score_collapse"],
            })

    macro = []
    for method in METHODS:
        values = data[method]
        macro.append({
            "method": method,
            "best_coef_arithmetic_macro": float(np.mean([
                values[t]["best_coef"] for t in TASKS
            ])),
            "best_coef_fisher_macro": fisher_mean([
                values[t]["best_coef"] for t in TASKS
            ]),
            "best_avg_arithmetic_macro": float(np.mean([
                values[t]["best_avg_coef"] for t in TASKS
            ])),
            "mse_macro": float(np.mean([
                values[t]["mse"] for t in TASKS
            ])),
        })
    gates = {
        method: _method_gate(
            data[method], data["base"], data["pretrain_only"]
        )
        for method in STAGE_METHODS
    }
    spca_pcgrad = _component_gate(data["spca"], data["pcgrad"])
    spca_cap = _component_gate(data["spca"], data["norm_cap"])
    spca_results = [data["spca"][task]["result"] for task in TASKS]
    projection_rate = float(np.mean([
        row["projection_trigger_rate"] for row in spca_results
    ]))
    cap_rate = float(np.mean([
        row["cap_trigger_rate"] for row in spca_results
    ]))
    max_post_harm = max(
        row["max_post_projection_harm_ratio_on_conflict"]
        for row in spca_results
    )
    max_used_ratio = max(
        row["max_used_norm_ratio"] for row in spca_results
    )
    old_retention_rows = read_csv(
        old_transfer / "recovery_retention_per_task.csv"
    )
    old_forget = {
        row["task"]: float(row["forget_percent"])
        for row in old_retention_rows
        if row["state"] == "supervised_final"
        and row["target_modality"] == "overall"
    }
    retention_checks = {
        task: (
            data["spca"][task]["result"]["forget_final_percent"]
            <= 0.8 * old_forget[task]
        )
        for task in TASKS
    }
    retention_pass = all(retention_checks.values())
    mechanism_checks = {
        "projection_trigger_rate_10pct": projection_rate >= 0.10,
        "cap_trigger_rate_10pct": cap_rate >= 0.10,
        "post_projection_harm_near_zero": max_post_harm <= 1e-8,
        "used_norm_ratio_capped": max_used_ratio <= 0.5 + 1e-6,
        "recovery_retention_all_tasks_20pct_better": retention_pass,
    }
    spca_complete = (
        gates["spca"]["passed"]
        and spca_pcgrad["passed"]
        and spca_cap["passed"]
        and all(mechanism_checks.values())
    )
    if spca_complete:
        decision = "SPCA_CMSR_COMPONENTS_PASS"
    else:
        passing = [
            method for method in ("norm_cap", "pcgrad", "joint")
            if gates[method]["passed"]
        ]
        if passing:
            macro_avg = {
                row["method"]: row["best_avg_arithmetic_macro"]
                for row in macro
            }
            winner = max(passing, key=lambda method: macro_avg[method])
            decision = {
                "norm_cap": "NORM_CAP_SIGNAL_ONLY",
                "pcgrad": "PCGRAD_SIGNAL_ONLY",
                "joint": "JOINT_RECOVERY_SIGNAL_ONLY",
            }[winner]
        else:
            decision = "CMSR_TRANSFER_FIX_FAIL"

    paired = []
    for method in STAGE_METHODS:
        for comparator in ("base", "pretrain_only", "pcgrad", "norm_cap"):
            if comparator == method:
                continue
            differences = [
                data[method][task]["best_coef"]
                - data[comparator][task]["best_coef"]
                for task in TASKS
            ]
            paired.append({
                "method": method,
                "comparator": comparator,
                "coef_macro_difference": float(np.mean(differences)),
                "coef_median_difference": float(np.median(differences)),
                "wins": sum(value > 0 for value in differences),
                "ties": sum(value == 0 for value in differences),
                "losses": sum(value < 0 for value in differences),
                "leave_largest_gain_out_macro": float(
                    np.mean(sorted(differences)[:-1])
                ),
            })
    gradient_rows = [{
        "task": task,
        "mode": "spca",
        "scope": "overall",
        "gradient_variant": "used_recovery",
        "module_group": "overall",
        "projection_trigger_rate": data["spca"][task]["result"][
            "projection_trigger_rate"
        ],
        "cap_trigger_rate": data["spca"][task]["result"][
            "cap_trigger_rate"
        ],
        "negative_sign_conflict_rate": data["spca"][task]["result"][
            "negative_sign_conflict_rate"
        ],
        "material_conflict_rate": data["spca"][task]["result"][
            "material_conflict_rate"
        ],
        "raw_norm_ratio": data["spca"][task]["result"]["raw_norm_ratio"],
        "used_norm_ratio": data["spca"][task]["result"]["used_norm_ratio"],
        "post_projection_harm_ratio": data["spca"][task]["result"][
            "post_projection_harm_ratio"
        ],
        "max_post_projection_harm_ratio_on_conflict": data["spca"][task][
            "result"
        ]["max_post_projection_harm_ratio_on_conflict"],
        "max_used_norm_ratio": data["spca"][task]["result"][
            "max_used_norm_ratio"
        ],
    } for task in TASKS]
    for method in STAGE_METHODS:
        for task in TASKS:
            module_rows = []
            for path in sorted(
                    (root / method / task / "gradient_epochs").glob(
                        "module_*.csv"
                    )):
                module_rows.extend(read_csv(path))
            for variant in ("raw_weighted_recovery", "used_recovery"):
                selected_variant = [
                    row for row in module_rows
                    if row["gradient_variant"] == variant
                ]
                for group in sorted(set(
                        row["module_group"] for row in selected_variant)):
                    selected = [
                        row for row in selected_variant
                        if row["module_group"] == group
                    ]
                    gradient_rows.append({
                        "task": task,
                        "mode": method,
                        "scope": "module",
                        "gradient_variant": variant,
                        "module_group": group,
                        "negative_sign_conflict_rate": float(np.mean([
                            row["negative_sign_conflict"] == "True"
                            for row in selected
                        ])),
                        "material_conflict_rate": float(np.mean([
                            row["material_conflict"] == "True"
                            for row in selected
                        ])),
                        "cosine_mean": float(np.mean([
                            float(row["cosine"]) for row in selected
                        ])),
                        "norm_ratio_median": float(np.median([
                            float(row["norm_ratio"]) for row in selected
                        ])),
                        "harm_ratio_median": float(np.median([
                            float(row["harm_ratio"]) for row in selected
                        ])),
                    })
    retention_rows = [{
        "task": task,
        "pretrain_only_forget_final_percent": old_forget[task],
        "spca_forget_final_percent": data["spca"][task]["result"][
            "forget_final_percent"
        ],
        "required_maximum": 0.8 * old_forget[task],
        "passed": retention_checks[task],
    } for task in TASKS]
    cost_rows = [{
        "task": task,
        "method": method,
        "trainable_parameter_count": data[method][task]["result"].get(
            "trainable_parameter_count", "historical"
        ),
        "decoder_parameter_count": data[method][task]["result"].get(
            "decoder_parameter_count", 0
        ),
        "elapsed_seconds": data[method][task]["result"].get(
            "elapsed_seconds", "historical"
        ),
    } for method in METHODS for task in TASKS]

    write_csv(output / "stage_c_per_task.csv", per_task)
    write_csv(output / "stage_c_macro.csv", macro)
    write_csv(output / "stage_c_best_avg.csv", [
        {"task": task, **{
            method: data[method][task]["best_avg_coef"] for method in METHODS
        }} for task in TASKS
    ])
    write_csv(output / "stage_c_paired_differences.csv", paired)
    write_csv(output / "stage_c_mse.csv", [
        row for row in per_task
    ])
    write_csv(output / "stage_c_collapse.csv", [
        {"task": task, **{
            method: data[method][task]["score_collapse"] for method in METHODS
        }} for task in TASKS
    ])
    write_csv(output / "stage_c_gradient_statistics.csv", gradient_rows)
    write_csv(output / "stage_c_recovery_retention.csv", retention_rows)
    write_csv(output / "stage_c_cost_comparison.csv", cost_rows)
    gate = {
        "decision": decision,
        "method_gates": gates,
        "spca_vs_pcgrad": spca_pcgrad,
        "spca_vs_norm_cap": spca_cap,
        "mechanism_checks": mechanism_checks,
        "retention_checks": retention_checks,
    }
    write_json(output / "stage_c_gate.json", gate)
    final = """# CMSR 评分优先分量消融最终结论

唯一分类：`{decision}`。

1. 真遗忘与坐标漂移：见 `forgetting_classification.json`。
2. weighted recovery / score NormRatio：见 `material_conflict_per_task.csv`。
3. Material Conflict：见 `material_conflict_per_task.csv`。
4. 负收益动作 HarmRatio：见同表和模块表。
5. Joint 是否优于 Pretrain Only：`{joint}`。
6. PCGrad Only 是否独立通过：`{pcgrad}`。
7. Norm Cap Only 是否独立通过：`{cap}`。
8. SPCA 是否同时超过两者：PCGrad `{spca_pc}`，Cap `{spca_cap}`。
9. 多数任务覆盖与单任务驱动：见 `stage_c_paired_differences.csv`。
10. 恢复保持 Gate：`{retention}`。
11. projection/cap 实际触发：`{project:.1f}% / {cap_rate:.1f}%`。
12. 当前成立的结论：`{decision}`。
13. 只有 `SPCA_CMSR_COMPONENTS_PASS` 才值得人工评审后考虑 Ordered 组合；本脚本不会自动组合。
14. 若为 `CMSR_TRANSFER_FIX_FAIL`，按预注册规则永久关闭 CMSR Joint/PCGrad/Cap/SPCA 路线。

历史 `CMSR_SCREEN_FAIL` 保持不变，本表不覆盖旧结论。
""".format(
        decision=decision,
        joint=gates["joint"]["passed"],
        pcgrad=gates["pcgrad"]["passed"],
        cap=gates["norm_cap"]["passed"],
        spca_pc=spca_pcgrad["passed"],
        spca_cap=spca_cap["passed"],
        retention=retention_pass,
        project=projection_rate * 100,
        cap_rate=cap_rate * 100,
    )
    (output / "final_decision.md").write_text(final, encoding="utf-8")
    print(decision)


STAGE_METHODS = ("joint", "pcgrad", "norm_cap", "spca")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("diagnostic", "stage_c"), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--old_transfer_root", default="reports/cmsr_transfer"
    )
    parser.add_argument("--stage_a_root", default="results/cmsr_stage_a_seed0")
    parser.add_argument(
        "--replay_root", default="results/cmsr_transfer_diagnosis_seed0/replay"
    )
    parser.add_argument(
        "--output_dir", default="reports/cmsr_score_priority"
    )
    args = parser.parse_args()
    if args.stage == "diagnostic":
        summarize_diagnostic(args)
    else:
        summarize_stage_c(args)


if __name__ == "__main__":
    main()
