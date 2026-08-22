import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


TASKS = ("Ball", "Clubs", "Hoop", "Ribbon")
CORE_FACTORS = ("difficulty", "execution")


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fisher_mean(values):
    values = np.clip(np.asarray(values, dtype=np.float64), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))))


def load_results(root, methods):
    results = {}
    for task in TASKS:
        for method in methods:
            path = root / task / method / "vsft_result.json"
            if not path.exists():
                raise FileNotFoundError(str(path))
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("status") != "complete":
                raise ValueError("incomplete result: " + str(path))
            if value.get("task") != task or value.get("method") != method:
                raise ValueError("task/method metadata mismatch: " + str(path))
            results[(task, method)] = value
    return results


def total_rows(results, methods):
    rows = []
    for task in TASKS:
        for method in methods:
            value = results[(task, method)]
            test = value["final_test"]
            rows.append({
                "task": task,
                "method": method,
                "seed": value["seed"],
                "selected_dev_epoch": value["selected_dev_epoch"],
                "selected_optimizer_steps": value["selected_optimizer_steps"],
                "validation_srcc": value["development_validation"]["srcc"],
                "test_srcc": test["srcc"],
                "test_mse": test["mse"],
                "test_mae": test["mae"],
                "test_bias": test["signed_bias"],
                "prediction_std": test["prediction_std"],
                "ground_truth_std": test["ground_truth_std"],
                "std_ratio": test["std_ratio"],
                "score_collapse": test["score_collapse"],
                "parameter_count": value["parameter_count"],
                "auxiliary_parameter_count": value["auxiliary_parameter_count"],
                "loss_scale_warning_epochs": len(
                    value.get("loss_scale_warnings", [])
                ),
            })
    return rows


def macro_rows(results, methods):
    rows = []
    for method in methods:
        srcc = [results[(task, method)]["final_test"]["srcc"] for task in TASKS]
        mse = [results[(task, method)]["final_test"]["mse"] for task in TASKS]
        rows.append({
            "method": method,
            "arithmetic_macro_srcc": float(np.mean(srcc)),
            "fisher_macro_srcc": fisher_mean(srcc),
            "macro_mse": float(np.mean(mse)),
            "task_count": len(TASKS),
        })
    return rows


def factor_rows(results, methods):
    rows = []
    for task in TASKS:
        for method in methods:
            if method == "base":
                continue
            for split_name, result_name in (
                    ("validation", "development_validation"),
                    ("test", "final_test")):
                rubric = results[(task, method)][result_name].get("rubric", {})
                for factor, metrics in rubric.get("factor_metrics", {}).items():
                    rows.append({
                        "task": task,
                        "method": method,
                        "split": split_name,
                        "factor": factor,
                        **metrics,
                    })
    return rows


def rule_rows(results, methods, manifest):
    audit = manifest.get("rule_audit", {})
    rows = [{
        "source": "ground_truth_label_audit",
        "task": "ALL_RG",
        "method": "labels",
        "split": "train_and_test",
        "mse": float(audit.get("std_residual", 0.0)) ** 2
        + float(audit.get("mean_residual", 0.0)) ** 2,
        "mae": audit.get("mae", ""),
        "srcc": "",
        "within_0p01": audit.get("within_0.01", ""),
    }]
    for task in TASKS:
        for method in methods:
            if method == "base":
                continue
            for split_name, result_name in (
                    ("validation", "development_validation"),
                    ("test", "final_test")):
                rule = results[(task, method)][result_name].get(
                    "rubric", {}
                ).get("rule")
                if rule:
                    rows.append({
                        "source": "predicted_factors",
                        "task": task,
                        "method": method,
                        "split": split_name,
                        "mse": rule["reconstructed_total_mse"],
                        "mae": rule["reconstructed_total_mae"],
                        "srcc": rule["reconstructed_total_srcc"],
                        "within_0p01": "",
                    })
    return rows


def protocol_rows(results, methods):
    rows = []
    for task in TASKS:
        for method in methods:
            integrity = results[(task, method)]["protocol_integrity"]
            rows.append({
                "task": task,
                "method": method,
                "test_evaluations": integrity["test_evaluations"],
                "phase_b_fresh": not integrity["phase_b_loaded_phase_a_weights"],
                "full_train_ids": integrity["phase_b_uses_all_official_train_ids"],
                "test_excluded": integrity["official_test_excluded_from_training"],
                "step_budget_exact": integrity["optimizer_step_budget_exact"],
                "initial_pamfn_hash_match": integrity["initial_pamfn_hash_match"],
                "git_commit_available": integrity.get(
                    "git_commit_available", False
                ),
            })
    return rows


def factor_gate(results):
    differences = np.asarray([
        results[(task, "factor_aux")]["final_test"]["srcc"]
        - results[(task, "base")]["final_test"]["srcc"]
        for task in TASKS
    ])
    base_mse = np.mean([
        results[(task, "base")]["final_test"]["mse"] for task in TASKS
    ])
    aux_mse = np.mean([
        results[(task, "factor_aux")]["final_test"]["mse"] for task in TASKS
    ])
    factor_checks = {}
    for factor in CORE_FACTORS:
        correlations = [
            results[(task, "factor_aux")]["final_test"]["rubric"]
            ["factor_metrics"][factor]["srcc"]
            for task in TASKS
        ]
        factor_checks[factor] = {
            "macro_srcc": float(np.mean(correlations)),
            "positive_actions": int(np.sum(np.asarray(correlations) > 0)),
        }
    new_collapse = any(
        results[(task, "factor_aux")]["final_test"]["score_collapse"]
        and not results[(task, "base")]["final_test"]["score_collapse"]
        for task in TASKS
    )
    checks = {
        "macro_srcc_gain_at_least_0p005": bool(
            float(differences.mean()) >= 0.005
        ),
        "at_least_3_of_4_non_decline": bool(
            int(np.sum(differences >= 0)) >= 3
        ),
        "median_difference_nonnegative": bool(
            float(np.median(differences)) >= 0
        ),
        "macro_mse_within_2_percent": bool(
            aux_mse <= base_mse * 1.02
        ),
        "no_new_score_collapse": bool(not new_collapse),
        "difficulty_macro_positive": bool(
            factor_checks["difficulty"]["macro_srcc"] > 0
        ),
        "difficulty_positive_in_3_of_4": bool(
            factor_checks["difficulty"]["positive_actions"] >= 3
        ),
        "execution_macro_positive": bool(
            factor_checks["execution"]["macro_srcc"] > 0
        ),
        "execution_positive_in_3_of_4": bool(
            factor_checks["execution"]["positive_actions"] >= 3
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "macro_srcc_gain": float(differences.mean()),
        "median_srcc_gain": float(np.median(differences)),
        "non_decline_actions": int(np.sum(differences >= 0)),
        "per_action_srcc_gain": dict(zip(TASKS, differences.tolist())),
        "macro_mse_relative_change": float(aux_mse / base_mse - 1.0),
        "factor_checks": factor_checks,
    }


def rule_gate(results):
    differences = np.asarray([
        results[(task, "factor_rule")]["final_test"]["srcc"]
        - results[(task, "factor_aux")]["final_test"]["srcc"]
        for task in TASKS
    ])
    aux_mse = np.mean([
        results[(task, "factor_aux")]["final_test"]["mse"] for task in TASKS
    ])
    rule_mse = np.mean([
        results[(task, "factor_rule")]["final_test"]["mse"] for task in TASKS
    ])
    aux_recon = np.mean([
        results[(task, "factor_aux")]["final_test"]["rubric"]["rule"]
        ["reconstructed_total_mse"] for task in TASKS
    ])
    rule_recon = np.mean([
        results[(task, "factor_rule")]["final_test"]["rubric"]["rule"]
        ["reconstructed_total_mse"] for task in TASKS
    ])
    reduction = 1.0 - rule_recon / max(aux_recon, 1e-12)
    checks = {
        "macro_srcc_gain_at_least_0p002": bool(
            float(differences.mean()) >= 0.002
        ),
        "at_least_3_of_4_non_decline": bool(
            int(np.sum(differences >= 0)) >= 3
        ),
        "macro_mse_within_2_percent": bool(
            rule_mse <= aux_mse * 1.02
        ),
        "rule_reconstruction_mse_reduced_20_percent": bool(
            reduction >= 0.20
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "macro_srcc_gain": float(differences.mean()),
        "non_decline_actions": int(np.sum(differences >= 0)),
        "per_action_srcc_gain": dict(zip(TASKS, differences.tolist())),
        "macro_mse_relative_change": float(rule_mse / aux_mse - 1.0),
        "rule_reconstruction_mse_reduction": float(reduction),
    }


def write_decision(path, decision, factor, rule=None):
    payload = {
        "decision": decision,
        "factor_aux_gate": factor,
        "factor_rule_gate": rule,
    }
    lines = [
        "# Rubric-Factorized Multimodal AQA Go/No-Go",
        "",
        "Final decision: `{}`".format(decision),
        "",
        "```json",
        json.dumps(payload, indent=2),
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", default="results/rubric_rg_seed0")
    parser.add_argument(
        "--output_dir", default="reports/rubric/formal_seed0"
    )
    parser.add_argument("--stage", choices=("factor_aux", "final"), required=True)
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        Path("reports/rubric/data_manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("decision") != "RUBRIC_DATA_PASS":
        write_decision(output / "final_decision.md", "RUBRIC_DATA_FAIL", {})
        print("RUBRIC_DATA_FAIL")
        sys.exit(2)
    methods = (
        ("base", "factor_aux")
        if args.stage == "factor_aux"
        else ("base", "factor_aux", "factor_rule")
    )
    results = load_results(root, methods)
    write_csv(output / "rg_seed0_per_action.csv", total_rows(results, methods))
    write_csv(output / "rg_seed0_macro.csv", macro_rows(results, methods))
    write_csv(
        output / "factor_prediction_metrics.csv",
        factor_rows(results, methods),
    )
    write_csv(
        output / "rule_consistency.csv",
        rule_rows(results, methods, manifest),
    )
    write_csv(
        output / "protocol_integrity.csv",
        protocol_rows(results, methods),
    )
    factor = factor_gate(results)
    (output / "factor_aux_gate.json").write_text(
        json.dumps(factor, indent=2) + "\n", encoding="utf-8"
    )
    if not factor["passed"]:
        write_decision(
            output / "final_decision.md", "RUBRIC_FACTOR_FAIL", factor
        )
        print("RUBRIC_FACTOR_FAIL")
        sys.exit(3)
    if args.stage == "factor_aux":
        print("RUBRIC_FACTOR_PASS")
        return
    rule = rule_gate(results)
    decision = (
        "RUBRIC_FACTOR_RULE_PASS"
        if rule["passed"] else "RUBRIC_FACTOR_PASS_RULE_FAIL"
    )
    write_decision(output / "final_decision.md", decision, factor, rule)
    print(decision)


if __name__ == "__main__":
    main()
