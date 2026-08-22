import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


TASKS = ("Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "factor_aux")
FACTORS = ("difficulty", "execution")


def _write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fisher(values):
    values = np.clip(np.asarray(values, dtype=np.float64), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))))


def _srcc(prediction, target):
    value, _ = spearmanr(prediction, target)
    return float(value)


def _load_predictions(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return (
        [row["sample_id"] for row in rows],
        np.asarray([float(row["ground_truth"]) for row in rows]),
        np.asarray([float(row["prediction"]) for row in rows]),
    )


def load_results(root, filename="fixed_budget_result.json"):
    values = {}
    for task in TASKS:
        for method in METHODS:
            directory = root / task / method
            result = json.loads((directory / filename).read_text(encoding="utf-8"))
            if result.get("status") != "complete":
                raise ValueError("incomplete result: " + str(directory))
            if result.get("diagnostic_label") != "FIXED_BUDGET_POSTHOC_DIAGNOSTIC":
                raise ValueError("wrong protocol label: " + str(directory))
            ids, target, prediction = _load_predictions(
                directory / "final_test_predictions.csv"
            )
            values[(task, method)] = {
                "result": result,
                "ids": ids,
                "target": target,
                "prediction": prediction,
                "trace": json.loads(
                    (directory / "fairness_trace.json").read_text(encoding="utf-8")
                ),
                "integrity": json.loads(
                    (directory / "protocol_integrity.json").read_text(encoding="utf-8")
                ),
            }
    return values


def paired_bootstrap(values, iterations, seed):
    rng = np.random.RandomState(seed)
    action_samples = {task: [] for task in TASKS}
    for task in TASKS:
        base = values[(task, "base")]
        aux = values[(task, "factor_aux")]
        if base["ids"] != aux["ids"] or not np.array_equal(base["target"], aux["target"]):
            raise ValueError("prediction pairing mismatch: " + task)
        count = len(base["ids"])
        for _ in range(iterations):
            indices = rng.randint(0, count, size=count)
            difference = _srcc(aux["prediction"][indices], aux["target"][indices]) - _srcc(
                base["prediction"][indices], base["target"][indices]
            )
            action_samples[task].append(difference)
    rows = []
    arrays = []
    for task in TASKS:
        sample = np.asarray(action_samples[task], dtype=np.float64)
        arrays.append(sample)
        rows.append({
            "scope": task,
            "bootstrap_iterations": iterations,
            "mean_delta_srcc": float(np.nanmean(sample)),
            "ci_lower_2p5": float(np.nanpercentile(sample, 2.5)),
            "ci_upper_97p5": float(np.nanpercentile(sample, 97.5)),
            "probability_delta_positive": float(np.nanmean(sample > 0)),
            "seed": seed,
        })
    macro = np.nanmean(np.stack(arrays, axis=1), axis=1)
    rows.append({
        "scope": "Macro",
        "bootstrap_iterations": iterations,
        "mean_delta_srcc": float(np.nanmean(macro)),
        "ci_lower_2p5": float(np.nanpercentile(macro, 2.5)),
        "ci_upper_97p5": float(np.nanpercentile(macro, 97.5)),
        "probability_delta_positive": float(np.nanmean(macro > 0)),
        "seed": seed,
    })
    return rows


def _gate(values):
    deltas = np.asarray([
        values[(task, "factor_aux")]["result"]["final_test"]["srcc"]
        - values[(task, "base")]["result"]["final_test"]["srcc"]
        for task in TASKS
    ])
    base_mse = np.mean([
        values[(task, "base")]["result"]["final_test"]["mse"] for task in TASKS
    ])
    aux_mse = np.mean([
        values[(task, "factor_aux")]["result"]["final_test"]["mse"] for task in TASKS
    ])
    new_collapse = any(
        values[(task, "factor_aux")]["result"]["final_test"]["score_collapse"]
        and not values[(task, "base")]["result"]["final_test"]["score_collapse"]
        for task in TASKS
    )
    factors = {}
    for factor in FACTORS:
        correlations = np.asarray([
            values[(task, "factor_aux")]["result"]["final_test"]["rubric"]
            ["factor_metrics"][factor]["srcc"] for task in TASKS
        ])
        factors[factor] = {
            "macro_srcc": float(correlations.mean()),
            "positive_actions": int(np.sum(correlations > 0)),
        }
    checks = {
        "macro_delta_at_least_0p005": bool(deltas.mean() >= 0.005),
        "at_least_3_of_4_non_decline": bool(np.sum(deltas >= 0) >= 3),
        "median_delta_nonnegative": bool(np.median(deltas) >= 0),
        "macro_mse_degradation_at_most_2_percent": bool(aux_mse <= base_mse * 1.02),
        "no_new_severe_score_collapse": bool(not new_collapse),
        "difficulty_macro_positive": bool(factors["difficulty"]["macro_srcc"] > 0),
        "difficulty_positive_at_least_3_of_4": bool(
            factors["difficulty"]["positive_actions"] >= 3
        ),
        "execution_macro_positive": bool(factors["execution"]["macro_srcc"] > 0),
        "execution_positive_at_least_3_of_4": bool(
            factors["execution"]["positive_actions"] >= 3
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "macro_delta_srcc": float(deltas.mean()),
        "median_delta_srcc": float(np.median(deltas)),
        "non_decline_actions": int(np.sum(deltas >= 0)),
        "wins_ties_losses": {
            "wins": int(np.sum(deltas > 0)),
            "ties": int(np.sum(deltas == 0)),
            "losses": int(np.sum(deltas < 0)),
        },
        "macro_mse_relative_change": float(aux_mse / max(base_mse, 1e-12) - 1),
        "per_action_delta": dict(zip(TASKS, deltas.tolist())),
        "factors": factors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", default="results/rubric_fixed_budget_seed0")
    parser.add_argument("--vsft_root", default="results/rubric_rg_seed0")
    parser.add_argument("--output_dir", default="reports/rubric_fixed_budget")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260817)
    args = parser.parse_args()
    root = Path(args.input_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    values = load_results(root)

    metric_rows = []
    protocol_rows = []
    factor_rows = []
    loss_rows = []
    for task in TASKS:
        for method in METHODS:
            value = values[(task, method)]
            result = value["result"]
            test = result["final_test"]
            metric_rows.append({
                "task": task, "method": method, "seed": result["seed"],
                "optimizer_steps": result["actual_optimizer_steps"],
                "srcc": test["srcc"], "mse": test["mse"],
                "mae": test["mae"], "signed_bias": test["signed_bias"],
                "prediction_std": test["prediction_std"],
                "ground_truth_std": test["ground_truth_std"],
                "std_ratio": test["std_ratio"],
                "score_collapse": test["score_collapse"],
                "loss_scale_warning_count": result["loss_scale_warning_count"],
            })
            integrity = value["integrity"]
            trace = value["trace"]
            protocol_rows.append({
                "task": task, "method": method,
                **integrity,
                "initial_pamfn_state_hash": trace["initial_pamfn_state_hash"],
                "initial_score_head_hash": trace["initial_score_head_hash"],
                "sample_order_hash": trace["fulltrain_sample_order_hash"],
                "crop_trace_hash": trace["fulltrain_crop_trace_hash"],
            })
            rubric = test.get("rubric", {})
            for factor, metrics in rubric.get("factor_metrics", {}).items():
                factor_rows.append({
                    "task": task, "method": method, "factor": factor, **metrics
                })
            history = root / task / method / "loss_scale_history.jsonl"
            for line in history.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    loss_rows.append(json.loads(line))
    _write_csv(output / "per_action_metrics.csv", metric_rows)
    _write_csv(output / "protocol_integrity.csv", protocol_rows)
    _write_csv(output / "factor_prediction_metrics.csv", factor_rows)
    _write_csv(output / "loss_scale_history.csv", loss_rows)

    paired_rows = []
    for task in TASKS:
        base = values[(task, "base")]["result"]["final_test"]
        aux = values[(task, "factor_aux")]["result"]["final_test"]
        paired_rows.append({
            "task": task,
            "base_srcc": base["srcc"], "factor_aux_srcc": aux["srcc"],
            "delta_srcc": aux["srcc"] - base["srcc"],
            "base_mse": base["mse"], "factor_aux_mse": aux["mse"],
            "mse_relative_change": aux["mse"] / max(base["mse"], 1e-12) - 1,
        })
    _write_csv(output / "paired_differences.csv", paired_rows)
    gate = _gate(values)
    macro_rows = []
    for method in METHODS:
        srcc = [values[(task, method)]["result"]["final_test"]["srcc"] for task in TASKS]
        mse = [values[(task, method)]["result"]["final_test"]["mse"] for task in TASKS]
        without_ribbon = srcc[:3]
        macro_rows.append({
            "method": method,
            "arithmetic_macro_srcc": float(np.mean(srcc)),
            "fisher_macro_srcc_diagnostic": _fisher(srcc),
            "macro_mse": float(np.mean(mse)),
            "macro_srcc_without_ribbon_diagnostic": float(np.mean(without_ribbon)),
        })
    _write_csv(output / "macro_summary.csv", macro_rows)
    _write_csv(
        output / "bootstrap_ci.csv",
        paired_bootstrap(values, args.bootstrap, args.seed),
    )

    comparison = []
    vsft_root = Path(args.vsft_root)
    for task in TASKS:
        for method in METHODS:
            formal = json.loads(
                (vsft_root / task / method / "vsft_result.json").read_text(encoding="utf-8")
            )
            fixed = values[(task, method)]["result"]
            comparison.append({
                "task": task, "method": method,
                "vsft_selected_steps": formal["selected_optimizer_steps"],
                "vsft_srcc": formal["final_test"]["srcc"],
                "fixed_steps": fixed["actual_optimizer_steps"],
                "fixed_srcc": fixed["final_test"]["srcc"],
                "fixed_minus_vsft_srcc": (
                    fixed["final_test"]["srcc"] - formal["final_test"]["srcc"]
                ),
            })
    _write_csv(output / "vsft_vs_fixed_budget.csv", comparison)

    decision = (
        "FIXED_BUDGET_FACTOR_SIGNAL_PASS"
        if gate["passed"] else "FIXED_BUDGET_FACTOR_FAIL"
    )
    next_choice = (
        "A：保留冻结的 FactorAux，下一步仅验证 seed 1/2。"
        if gate["passed"]
        else "B：永久关闭 Rubric-Factor 变体，下一步转向 MTL-AQA 外部验证。"
    )
    comparison_lines = []
    for row in comparison:
        comparison_lines.append(
            "- {task}/{method}: VSFT {vsft_srcc:.6f} -> fixed "
            "{fixed_srcc:.6f} (Δ={fixed_minus_vsft_srcc:+.6f})".format(
                **row
            )
        )
    lines = [
        "# Rubric Factor 固定预算最终诊断",
        "",
        "协议标签：`FIXED_BUDGET_POSTHOC_DIAGNOSTIC`",
        "",
        "最终决策：`{}`".format(decision),
        "",
        "1. 是否严格采用原 PAMFN 固定预算？是；预算来自原配置和官方训练样本数。",
        "2. 是否使用验证集选预算、早停或 best checkpoint？否。",
        "3. Base 与 FactorAux 是否共享样本、crop、初始化及预训练分支？详见 protocol_integrity.csv；任一不一致均使运行失败。",
        "4. 固定预算下 FactorAux 的宏观 SRCC 增益为 `{:.6f}`。".format(gate["macro_delta_srcc"]),
        "5. 四动作非下降数为 `{}`，中位配对差为 `{:.6f}`。".format(
            gate["non_decline_actions"], gate["median_delta_srcc"]
        ),
        "6. Difficulty/Execution 是否形成有效信号：`{}`。".format(
            gate["checks"]["difficulty_macro_positive"]
            and gate["checks"]["difficulty_positive_at_least_3_of_4"]
            and gate["checks"]["execution_macro_positive"]
            and gate["checks"]["execution_positive_at_least_3_of_4"]
        ),
        "7. 下一步唯一选择：{}".format(next_choice),
        "",
        "说明：正式 VSFT 的 `RUBRIC_FACTOR_FAIL` 结论保持有效；本诊断不会覆盖或重写它。",
        "去除 Ribbon 的 macro 仅为诊断，不参与门禁。",
        "",
        "## VSFT 与固定预算逐动作对照",
        "",
        *comparison_lines,
        "",
        "```json",
        json.dumps(gate, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    (output / "final_decision.md").write_text("\n".join(lines), encoding="utf-8")
    print(decision)


if __name__ == "__main__":
    main()
