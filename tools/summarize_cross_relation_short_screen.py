#!/usr/bin/env python
import argparse
import csv
import json
import math
from pathlib import Path


ACTIONS = ("Ball", "Clubs", "Hoop", "Ribbon")
RUNS = {
    "independent": 0.0,
    "relation_1e-4": 1e-4,
    "relation_5e-4": 5e-4,
    "relation_1e-3": 1e-3,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize the RG cross-action relation short screen"
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--expected-epochs", type=int, default=20)
    return parser.parse_args()


def _read_records(path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON at {path}:{line_number}"
                ) from error
    return records


def _is_close(first, second, tolerance=1e-12):
    return abs(float(first) - float(second)) <= tolerance


def load_runs(root, expected_epochs):
    runs = {}
    for run_name, expected_weight in RUNS.items():
        directory = root / run_name
        history_path = directory / "joint_history.jsonl"
        if not history_path.exists():
            raise ValueError(f"missing history: {history_path}")
        for checkpoint in ("best_macro_common.pt", "last_common.pt"):
            path = directory / checkpoint
            if not path.exists() or path.stat().st_size == 0:
                raise ValueError(f"missing checkpoint: {path}")

        records = _read_records(history_path)
        epochs = [record.get("epoch") for record in records]
        if epochs != list(range(expected_epochs)):
            raise ValueError(
                f"{run_name}: expected epochs 0..{expected_epochs - 1}, "
                f"found {epochs}"
            )
        for record in records:
            if record.get("quality_mode") != "joint_independent":
                raise ValueError(f"{run_name}: unexpected quality_mode")
            if tuple(record.get("actions", ())) != ACTIONS:
                raise ValueError(f"{run_name}: unexpected action order")
            if not _is_close(
                    record.get("relation_weight", 0.0), expected_weight):
                raise ValueError(f"{run_name}: wrong relation_weight")
            for metric in ("macro_coef", "macro_mse"):
                if not math.isfinite(record["test"][metric]):
                    raise ValueError(
                        f"{run_name}: non-finite test {metric}"
                    )
        runs[run_name] = records
    return runs


def _rolling_best(records):
    values = []
    best_value = float("-inf")
    best_epoch = -1
    for record in records:
        values.append(record["test"]["macro_coef"])
        average = sum(values[-10:]) / len(values[-10:])
        if average > best_value:
            best_value = average
            best_epoch = record["epoch"]
    return best_value, best_epoch


def summarize_run(run_name, records):
    best = max(records, key=lambda record: record["test"]["macro_coef"])
    best_average, best_average_epoch = _rolling_best(records)
    quality = best["quality"]
    expected_weight = RUNS[run_name]
    relation_gradient_nonzero = {
        action: any(
            record["train"]["actions"][action].get(
                "relation_gradient_norm", 0.0
            ) > 0.0
            for record in records
        )
        for action in ACTIONS
    }
    action_metrics = {
        action: {
            "coef": best["test"]["actions"][action]["coef"],
            "mse": (
                best["test"]["actions"][action]["loss_x100"] / 100.0
            ),
        }
        for action in ACTIONS
    }
    return {
        "run": run_name,
        "relation_weight": expected_weight,
        "epochs": len(records),
        "best_common_epoch": best["epoch"],
        "best_common_macro_coef": best["test"]["macro_coef"],
        "mse_at_best_common": best["test"]["macro_mse"],
        "best_macro_avg_coef": best_average,
        "best_macro_avg_epoch": best_average_epoch,
        "actions_at_best_common": action_metrics,
        "relation_at_best": best["train"].get(
            "cross_action_relation", 0.0
        ),
        "weighted_relation_at_best": best["train"].get(
            "weighted_cross_action_relation", 0.0
        ),
        "distance_variance_at_best": quality[
            "adjacent_distance_variance_mean"
        ],
        "ordinal_violations_at_best": quality["ordinal_violations"],
        "margin_violations_at_best": quality["margin_violations"],
        "max_collapse_count": max(
            record["quality"]["prototype_collapse_count"]
            for record in records
        ),
        "relation_gradient_nonzero": relation_gradient_nonzero,
        "relation_mechanism_ok": (
            expected_weight == 0.0
            or all(relation_gradient_nonzero.values())
        ),
    }


def compare(candidate, reference):
    action_deltas = {
        action: (
            candidate["actions_at_best_common"][action]["coef"]
            - reference["actions_at_best_common"][action]["coef"]
        )
        for action in ACTIONS
    }
    mse_percent = 100.0 * (
        candidate["mse_at_best_common"]
        / reference["mse_at_best_common"] - 1.0
    )
    variance_percent = 100.0 * (
        candidate["distance_variance_at_best"]
        / reference["distance_variance_at_best"] - 1.0
    )
    comparison = {
        "delta_macro_coef": (
            candidate["best_common_macro_coef"]
            - reference["best_common_macro_coef"]
        ),
        "delta_macro_mse_percent": mse_percent,
        "delta_distance_variance_percent": variance_percent,
        "action_coef_deltas": action_deltas,
        "nonnegative_action_count": sum(
            value >= 0.0 for value in action_deltas.values()
        ),
    }
    comparison["passes"] = (
        comparison["delta_macro_coef"] >= 0.3
        and comparison["nonnegative_action_count"] >= 3
        and comparison["delta_macro_mse_percent"] <= 2.0
        and comparison["delta_distance_variance_percent"] < 0.0
        and candidate["ordinal_violations_at_best"] == 0
        and candidate["max_collapse_count"] == 0
        and candidate["relation_mechanism_ok"]
    )
    return comparison


def make_decision(summaries, comparisons):
    passing = [
        run_name for run_name, value in comparisons.items()
        if value["passes"]
    ]
    if passing:
        winner = max(
            passing,
            key=lambda run_name: summaries[run_name][
                "best_common_macro_coef"
            ],
        )
        return {
            "status": "advance_relation",
            "selected_run": winner,
            "message": (
                "At least one pre-registered relation weight passes the "
                "20-epoch screen; proceed only with the selected weight."
            ),
        }
    return {
        "status": "stop_cross_action",
        "selected_run": None,
        "message": (
            "No pre-registered relation weight passes all criteria; stop "
            "the cross-action direction without further weight tuning."
        ),
    }


def write_epoch_csv(path, runs):
    fields = [
        "run", "relation_weight", "epoch", "macro_coef", "macro_mse",
        "relation", "weighted_relation", "distance_variance",
        "ordinal_violations", "collapse_count",
    ]
    for action in ACTIONS:
        fields.extend((f"{action}_coef", f"{action}_mse"))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run_name, records in runs.items():
            for record in records:
                row = {
                    "run": run_name,
                    "relation_weight": record["relation_weight"],
                    "epoch": record["epoch"],
                    "macro_coef": record["test"]["macro_coef"],
                    "macro_mse": record["test"]["macro_mse"],
                    "relation": record["train"].get(
                        "cross_action_relation", 0.0
                    ),
                    "weighted_relation": record["train"].get(
                        "weighted_cross_action_relation", 0.0
                    ),
                    "distance_variance": record["quality"][
                        "adjacent_distance_variance_mean"
                    ],
                    "ordinal_violations": record["quality"][
                        "ordinal_violations"
                    ],
                    "collapse_count": record["quality"][
                        "prototype_collapse_count"
                    ],
                }
                for action in ACTIONS:
                    result = record["test"]["actions"][action]
                    row[f"{action}_coef"] = result["coef"]
                    row[f"{action}_mse"] = result["loss_x100"] / 100.0
                writer.writerow(row)


def write_report(path, summaries, comparisons, decision):
    lines = [
        "# 跨动作有序关系学习：20 Epoch 短筛选",
        "",
        "主指标使用每个分支自己的 best common checkpoint；四个动作来自同一个 epoch。",
        "",
        "| 分支 | 权重 | Common epoch | Macro SRCC | Best Avg | MSE | DistanceVar |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run_name in RUNS:
        value = summaries[run_name]
        lines.append(
            f"| {run_name} | {value['relation_weight']:.4g} | "
            f"{value['best_common_epoch']} | "
            f"{value['best_common_macro_coef']:.4f} | "
            f"{value['best_macro_avg_coef']:.4f} | "
            f"{value['mse_at_best_common']:.6f} | "
            f"{value['distance_variance_at_best']:.6f} |"
        )
    lines.extend((
        "",
        "| Relation分支 | ΔMacro | ΔMSE | ΔDistanceVar | 不下降动作 | 通过 |",
        "|---|---:|---:|---:|---:|---:|",
    ))
    for run_name, value in comparisons.items():
        lines.append(
            f"| {run_name} | {value['delta_macro_coef']:+.4f} | "
            f"{value['delta_macro_mse_percent']:+.2f}% | "
            f"{value['delta_distance_variance_percent']:+.2f}% | "
            f"{value['nonnegative_action_count']}/4 | "
            f"{'是' if value['passes'] else '否'} |"
        )
    lines.extend((
        "",
        "## 自动判定",
        "",
        f"- 状态：`{decision['status']}`",
        f"- 选中分支：`{decision['selected_run']}`",
        f"- 说明：{decision['message']}",
        "",
        "本判定只决定是否继续跨动作关系方向，不是论文最终结论。",
    ))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root, args.expected_epochs)
    summaries = {
        run_name: summarize_run(run_name, records)
        for run_name, records in runs.items()
    }
    reference = summaries["independent"]
    comparisons = {
        run_name: compare(summaries[run_name], reference)
        for run_name in RUNS if run_name != "independent"
    }
    decision = make_decision(summaries, comparisons)
    report = {
        "protocol": {
            "actions": ACTIONS,
            "seed": 0,
            "joint_epochs": args.expected_epochs,
            "primary_checkpoint": "best common macro",
            "success_threshold": {
                "delta_macro_coef": 0.3,
                "nonnegative_actions": 3,
                "max_mse_increase_percent": 2.0,
            },
        },
        "runs": summaries,
        "comparisons_vs_independent": comparisons,
        "decision": decision,
    }
    (output_dir / "screen_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_epoch_csv(output_dir / "screen_epoch_metrics.csv", runs)
    write_report(
        output_dir / "screen_report.md", summaries, comparisons, decision
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
