#!/usr/bin/env python3
"""Aggregate the fixed CMSR transfer diagnostics and apply the frozen gate."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
NEGATIVE_TASKS = ("Clubs", "Hoop", "Ribbon")
FROZEN_MODES = ("base", "temporal_recovery", "cmsr")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        "Object of type {} is not JSON serializable".format(
            type(value).__name__
        )
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def correlation(left, right):
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    value, _ = spearmanr(left, right)
    return None if not np.isfinite(value) else float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="results/cmsr_transfer_diagnosis_seed0"
    )
    parser.add_argument(
        "--stage_a_root", default="results/cmsr_stage_a_seed0"
    )
    parser.add_argument(
        "--output_dir", default="reports/cmsr_transfer"
    )
    args = parser.parse_args()
    root = Path(args.root)
    stage_root = Path(args.stage_a_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frozen_rows = []
    retention_rows = []
    conflict_batch_rows = []
    conflict_module_rows = []
    conflict_summary_rows = []
    parameter_rows = []
    historical_gains = {}
    historical_coef_gains = {}
    for task in TASKS:
        base_history = read_json(
            stage_root / task / "base" / "stage_a_result.json"
        )
        cmsr_history = read_json(
            stage_root / task / "cmsr" / "stage_a_result.json"
        )
        historical_gains[task] = (
            float(cmsr_history["best_avg_coef"])
            - float(base_history["best_avg_coef"])
        )
        historical_coef_gains[task] = (
            float(cmsr_history["best_coef"])
            - float(base_history["best_coef"])
        )
        for mode in FROZEN_MODES:
            result = read_json(
                root / "frozen_probe" / task / mode
                / "frozen_probe_result.json"
            )
            frozen_rows.append({
                "task": task,
                "encoder_mode": mode,
                "best_coef": result["best_coef"],
                "best_avg_coef": result["best_avg_coef"],
                "best_epoch": result["same_checkpoint"]["epoch"],
                "mse_at_best": result["same_checkpoint"]["mse"],
                "mae_at_best": result["same_checkpoint"]["mae"],
                "bias_at_best": result["same_checkpoint"]["signed_bias"],
                "prediction_std": result["same_checkpoint"]["prediction_std"],
                "score_collapse": result["same_checkpoint"]["score_collapse"],
                "initial_pamfn_hash": result["initial_pamfn_hash"],
                "initial_score_head_hash": result["initial_score_head_hash"],
                "loaded_encoder_hash": result["loaded_encoder_hash"],
                "encoder_hash": result["trained_encoder_hash"],
                "train_order_hash": result["supervised_train_order_hash"],
                "crop_trace_hash": result["supervised_crop_trace_hash"],
                "trainable_parameters": result["trainable_parameters"],
            })
        retention_rows.extend(read_csv(
            root / "retention" / task / "recovery_retention.csv"
        ))
        conflict_batch_rows.extend(read_csv(
            root / "conflict" / task / "gradient_conflict_batches.csv"
        ))
        conflict_module_rows.extend(read_csv(
            root / "conflict" / task / "gradient_conflict_modules.csv"
        ))
        conflict_summary_rows.extend(read_csv(
            root / "conflict" / task / "gradient_conflict_summary.csv"
        ))
        parameter_rows.extend(read_csv(
            root / "conflict" / task / "trainable_parameter_audit.csv"
        ))

    by_frozen = {
        (row["task"], row["encoder_mode"]): row
        for row in frozen_rows
    }
    fairness_issues = []
    for task in TASKS:
        rows = [row for row in frozen_rows if row["task"] == task]
        for field in (
                "initial_pamfn_hash", "initial_score_head_hash",
                "train_order_hash", "crop_trace_hash"):
            if len({row[field] for row in rows}) != 1:
                fairness_issues.append("{}:{}".format(task, field))
        for row in rows:
            if row["loaded_encoder_hash"] != row["encoder_hash"]:
                fairness_issues.append(
                    "{}:{}:encoder_mutated".format(
                        task, row["encoder_mode"]
                    )
                )
    if fairness_issues:
        raise RuntimeError(
            "CMSR_TRANSFER_FROZEN_FAIRNESS_FAIL: "
            + ",".join(fairness_issues)
        )
    probe_deltas = []
    for task in TASKS:
        base = float(by_frozen[(task, "base")]["best_coef"])
        temporal = float(
            by_frozen[(task, "temporal_recovery")]["best_coef"]
        )
        cmsr = float(by_frozen[(task, "cmsr")]["best_coef"])
        probe_deltas.append({
            "task": task,
            "cmsr_minus_base": cmsr - base,
            "cmsr_minus_temporal": cmsr - temporal,
        })
    cmsr_base = [row["cmsr_minus_base"] for row in probe_deltas]
    cmsr_temporal = [row["cmsr_minus_temporal"] for row in probe_deltas]
    gate_1a = (
        float(np.mean(cmsr_base)) >= 0.5
        and sum(value >= 0 for value in cmsr_base) >= 4
        and float(np.median(cmsr_base)) >= 0
    )
    gate_1b = (
        float(np.mean(cmsr_temporal)) >= 0.3
        and sum(value >= 0 for value in cmsr_temporal) >= 3
    )
    gate_1 = gate_1a and gate_1b

    retention_final = {}
    retention_best = {}
    for row in retention_rows:
        if (
                row["state"] == "supervised_best"
                and row["target_modality"] == "overall"):
            retention_best[row["task"]] = float(row["forget_percent"])
        if (
                row["state"] == "supervised_final"
                and row["target_modality"] == "overall"):
            retention_final[row["task"]] = float(row["forget_percent"])
    gain_values = [historical_gains[task] for task in TASKS]
    forget_values = [retention_final[task] for task in TASKS]
    forget_gain_correlation = correlation(forget_values, gain_values)
    forget_best_avg_correlation = correlation(
        [retention_best[task] for task in TASKS], gain_values
    )
    forget_final_coef_correlation = correlation(
        forget_values, [historical_coef_gains[task] for task in TASKS]
    )
    forget_best_coef_correlation = correlation(
        [retention_best[task] for task in TASKS],
        [historical_coef_gains[task] for task in TASKS],
    )
    gate_2a_global = (
        float(np.mean(forget_values)) >= 15.0
        and forget_gain_correlation is not None
        and forget_gain_correlation <= -0.5
    )
    gate_2a_negative = sum(
        retention_final[task] >= 20.0 for task in NEGATIVE_TASKS
    ) >= 2
    gate_2a = gate_2a_global or gate_2a_negative

    conflict_final = {}
    for row in conflict_summary_rows:
        if row["state"] == "supervised_final":
            conflict_final[row["task"]] = float(row["conflict_rate"])
    conflict_values = [conflict_final[task] for task in TASKS]
    conflict_gain_correlation = correlation(conflict_values, gain_values)
    gate_2b = (
        float(np.mean(conflict_values)) >= 0.30
        and (
            sum(value >= 0.40 for value in conflict_values) >= 3
            or (
                conflict_gain_correlation is not None
                and conflict_gain_correlation <= -0.5
            )
        )
    )
    gate_2 = gate_2a or gate_2b
    passed = gate_1 and gate_2
    decision = (
        "CMSR_TRANSFER_DIAGNOSIS_PASS"
        if passed else "CMSR_TRANSFER_DIAGNOSIS_FAIL"
    )
    failure_reason = (
        "" if passed else
        "CMSR_REPRESENTATION_NOT_AQA_USEFUL" if not gate_1 else
        "CMSR_TRANSFER_HYPOTHESIS_NOT_SUPPORTED"
    )

    frozen_macro_rows = []
    for mode in FROZEN_MODES:
        selected = [
            row for row in frozen_rows if row["encoder_mode"] == mode
        ]
        frozen_macro_rows.append({
            "encoder_mode": mode,
            "macro_best_coef": float(np.mean([
                float(row["best_coef"]) for row in selected
            ])),
            "macro_best_avg_coef": float(np.mean([
                float(row["best_avg_coef"]) for row in selected
            ])),
            "macro_mse_at_best": float(np.mean([
                float(row["mse_at_best"]) for row in selected
            ])),
            "collapse_tasks": int(sum(
                str(row["score_collapse"]).lower() == "true"
                for row in selected
            )),
        })

    module_summary_rows = []
    module_keys = sorted({
        (row["task"], row["state"], row["module_group"])
        for row in conflict_module_rows
    })
    for task, state, module in module_keys:
        selected = [
            row for row in conflict_module_rows
            if row["task"] == task
            and row["state"] == state
            and row["module_group"] == module
        ]
        module_summary_rows.append({
            "task": task,
            "state": state,
            "module_group": module,
            "mean_cosine": float(np.mean([
                float(row["cosine"]) for row in selected
            ])),
            "conflict_rate": float(np.mean([
                str(row["conflict"]).lower() == "true"
                for row in selected
            ])),
            "mean_score_norm": float(np.mean([
                float(row["score_norm"]) for row in selected
            ])),
            "mean_recovery_norm": float(np.mean([
                float(row["recovery_norm"]) for row in selected
            ])),
            "batch_count": len(selected),
        })

    write_csv(output / "frozen_probe_results.csv", frozen_rows)
    write_csv(output / "frozen_probe_per_task.csv", frozen_rows)
    write_csv(output / "frozen_probe_macro.csv", frozen_macro_rows)
    write_csv(output / "frozen_probe_deltas.csv", probe_deltas)
    write_csv(output / "recovery_retention.csv", retention_rows)
    write_csv(output / "recovery_retention_per_task.csv", retention_rows)
    write_csv(output / "gradient_conflict_batches.csv", conflict_batch_rows)
    write_csv(output / "gradient_conflict_per_batch.csv", conflict_batch_rows)
    write_csv(output / "gradient_conflict_modules.csv", conflict_module_rows)
    write_csv(output / "gradient_conflict_by_module.csv", module_summary_rows)
    write_csv(output / "gradient_conflict_summary.csv", conflict_summary_rows)
    write_csv(output / "gradient_conflict_per_task.csv", conflict_summary_rows)
    write_csv(output / "trainable_parameter_audit.csv", parameter_rows)
    write_csv(output / "shared_parameter_audit.csv", parameter_rows)
    gate = {
        "decision": decision,
        "failure_reason": failure_reason,
        "stage_b_allowed": bool(passed),
        "gate_1_frozen_probe": {
            "passed": gate_1,
            "cmsr_vs_base": {
                "passed": gate_1a,
                "macro_delta_coef": float(np.mean(cmsr_base)),
                "median_delta_coef": float(np.median(cmsr_base)),
                "nondeclining_tasks": int(sum(
                    value >= 0 for value in cmsr_base
                )),
            },
            "cmsr_vs_temporal": {
                "passed": gate_1b,
                "macro_delta_coef": float(np.mean(cmsr_temporal)),
                "nondeclining_tasks": int(sum(
                    value >= 0 for value in cmsr_temporal
                )),
            },
        },
        "gate_2_transfer_conflict": {
            "passed": gate_2,
            "retention_gate": {
                "passed": gate_2a,
                "global_condition": gate_2a_global,
                "negative_task_condition": gate_2a_negative,
                "macro_forget_final_percent": float(np.mean(forget_values)),
                "forget_vs_best_avg_gain_spearman": forget_gain_correlation,
                "forget_best_vs_best_avg_gain_spearman": (
                    forget_best_avg_correlation
                ),
                "forget_final_vs_best_coef_gain_spearman": (
                    forget_final_coef_correlation
                ),
                "forget_best_vs_best_coef_gain_spearman": (
                    forget_best_coef_correlation
                ),
                "negative_tasks_ge_20_percent": int(sum(
                    retention_final[task] >= 20.0
                    for task in NEGATIVE_TASKS
                )),
            },
            "gradient_gate": {
                "passed": gate_2b,
                "macro_conflict_rate": float(np.mean(conflict_values)),
                "tasks_ge_40_percent": int(sum(
                    value >= 0.40 for value in conflict_values
                )),
                "conflict_vs_best_avg_gain_spearman": (
                    conflict_gain_correlation
                ),
            },
        },
        "historical_cmsr_v1_best_avg_gains": historical_gains,
        "historical_cmsr_v1_best_coef_gains": historical_coef_gains,
    }
    (output / "transfer_diagnosis_gate.json").write_text(
        json.dumps(gate, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    (output / "diagnostic_gate.json").write_text(
        json.dumps(gate, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )

    task_lines = []
    for row in probe_deltas:
        task = row["task"]
        task_lines.append(
            "| {} | {:+.2f} | {:+.2f} | {:+.2f}% | {:.1f}% | {:+.2f} |"
            .format(
                task,
                row["cmsr_minus_base"],
                row["cmsr_minus_temporal"],
                retention_final[task],
                conflict_final[task] * 100.0,
                historical_gains[task],
            )
        )
    report = """# CMSR 迁移诊断总结

## 结论

`{decision}`；failure reason: `{failure_reason}`。本轮只回答“CMSR 表征是否含评分信息、是否在微调中遗忘、恢复与评分梯度是否冲突”，不产生新的性能主结果。

| Task | Frozen CMSR-Base Coef | Frozen CMSR-Temporal Coef | ForgetFinal | Final conflict rate | CMSR v1 Best Avg gain |
|---|---:|---:|---:|---:|---:|
{task_rows}

## 门控

- Gate 1（冻结评分探针）: `{gate1}`；CMSR-Base macro `{base_macro:+.2f}`，CMSR-Temporal macro `{temporal_macro:+.2f}`。
- Gate 2A（恢复遗忘）: `{gate2a}`；macro ForgetFinal `{forget_macro:+.2f}%`，与历史 Best Avg gain 的 Spearman `{forget_corr}`。
- Gate 2B（梯度冲突）: `{gate2b}`；macro conflict rate `{conflict_macro:.1f}%`，与历史 Best Avg gain 的 Spearman `{conflict_corr}`。

## 下一步

{next_step}

## 预注册问题回答范围

1. CMSR 表示是否更适合评分：由 FrozenCMSR 对 FrozenBase/Temporal 的硬门回答。
2. 恢复是否下降：由 P0/P1/P2 的 ForgetBest/ForgetFinal 回答。
3. 遗忘与性能方向：仅报告六任务 Spearman，作为诊断而非显著性结论。
4. 梯度冲突率：见 `gradient_conflict_per_task.csv`。
5. 冲突最严重模块：见 `gradient_conflict_by_module.csv`。
6. 负收益任务差异：主表直接并列 Clubs/Hoop/Ribbon 与其余任务。
7. 是否支持“迁移过程”假设：仅当 Gate 1 与 Gate 2 同时通过才回答“是”。
8–14. 涉及 SPCA/Stage B/Stage C，本轮未实现、未运行，因此不作答。
15. 若本轮 FAIL，按预注册规则永久关闭 CMSR；若 PASS，也只能等待人工确认后实现 Stage B。
""".format(
        decision=decision,
        failure_reason=failure_reason,
        task_rows="\n".join(task_lines),
        gate1=gate_1,
        base_macro=float(np.mean(cmsr_base)),
        temporal_macro=float(np.mean(cmsr_temporal)),
        gate2a=gate_2a,
        forget_macro=float(np.mean(forget_values)),
        forget_corr=forget_gain_correlation,
        gate2b=gate_2b,
        conflict_macro=float(np.mean(conflict_values)) * 100.0,
        conflict_corr=conflict_gain_correlation,
        next_step=(
            "两个硬门同时通过：可以单独立项实现 Stage B 的评分优先冲突感知微调；仍不得自动启动。"
            if passed else
            "硬门未同时通过：停止 CMSR 迁移优化，不实现 SPCA，也不进入 Legacy 正式训练。"
        ),
    )
    (output / "transfer_diagnosis_summary.md").write_text(
        report, encoding="utf-8"
    )
    (output / "diagnostic_report.md").write_text(
        report, encoding="utf-8"
    )
    print(decision)


if __name__ == "__main__":
    main()
