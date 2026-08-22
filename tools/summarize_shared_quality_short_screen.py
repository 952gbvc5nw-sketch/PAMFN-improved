#!/usr/bin/env python
import argparse
import csv
import json
import math
import os
import re
from pathlib import Path


MODES = ("joint_independent", "hard_shared", "shared_residual")
ACTIONS = ("Ball", "Clubs", "Hoop", "Ribbon")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize the common-checkpoint RG shared-quality screen"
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


def _mode_from_run(directory, records):
    mode = records[0].get("quality_mode")
    if mode:
        return mode
    for log_name in ("train.log", "smoke.log"):
        log_path = directory / log_name
        if not log_path.exists():
            continue
        match = re.search(
            r"Joint RG run: mode=([a-z_]+)",
            log_path.read_text(encoding="utf-8"),
        )
        if match:
            return match.group(1)
    return directory.name


def discover_runs(root, expected_epochs):
    runs = {}
    for directory in root.iterdir():
        history = directory / "joint_history.jsonl"
        if not directory.is_dir() or not history.exists():
            continue
        records = _read_records(history)
        if not records:
            raise ValueError(f"empty history: {history}")
        mode = _mode_from_run(directory, records)
        if mode not in MODES:
            continue
        if mode in runs:
            raise ValueError(f"duplicate run for mode={mode}")
        epochs = [record["epoch"] for record in records]
        if epochs != list(range(expected_epochs)):
            raise ValueError(
                f"{mode}: expected epochs 0..{expected_epochs - 1}, "
                f"found {epochs}"
            )
        for record in records:
            actions = tuple(record.get(
                "actions", record["test"]["actions"].keys()
            ))
            if actions != ACTIONS:
                raise ValueError(
                    f"{mode}: unexpected action order {actions}"
                )
            for name in ("macro_coef", "macro_mse"):
                if not math.isfinite(record["test"][name]):
                    raise ValueError(f"{mode}: non-finite {name}")
        runs[mode] = {
            "directory": directory,
            "records": records,
        }
    missing = [mode for mode in MODES if mode not in runs]
    if missing:
        raise ValueError(f"missing modes: {', '.join(missing)}")
    return runs


def _rolling_best(records):
    best_value = float("-inf")
    best_epoch = -1
    values = []
    for record in records:
        values.append(record["test"]["macro_coef"])
        average = sum(values[-10:]) / len(values[-10:])
        if average > best_value:
            best_value = average
            best_epoch = record["epoch"]
    return best_value, best_epoch


def summarize_mode(mode, records):
    best = max(records, key=lambda value: value["test"]["macro_coef"])
    best_average, best_average_epoch = _rolling_best(records)
    quality = best["quality"]
    gradients = {
        action: [
            record["train"]["actions"][action]
            ["gradient_contribution_ratio"]
            for record in records
        ]
        for action in ACTIONS
    }
    gradient_norms = [
        record["train"]["actions"][action]
        ["prototype_gradient_norm"]
        for record in records
        for action in ACTIONS
    ]
    action_metrics = {
        action: {
            "coef": best["test"]["actions"][action]["coef"],
            "mse": (
                best["test"]["actions"][action]["loss_x100"] / 100.0
            ),
            "diagnostic_best_coef": max(
                record["test"]["actions"][action]["coef"]
                for record in records
            ),
        }
        for action in ACTIONS
    }
    result = {
        "mode": mode,
        "epochs": len(records),
        "steps": records[-1]["global_step"],
        "best_common_epoch": best["epoch"],
        "best_common_macro_coef": best["test"]["macro_coef"],
        "mse_at_best_common": best["test"]["macro_mse"],
        "best_macro_avg_coef": best_average,
        "best_macro_avg_epoch": best_average_epoch,
        "last_macro_coef": records[-1]["test"]["macro_coef"],
        "last_macro_mse": records[-1]["test"]["macro_mse"],
        "actions_at_best_common": action_metrics,
        "effective_ordinal_violations": quality[
            "ordinal_violations"
        ],
        "effective_margin_violations": quality[
            "margin_violations"
        ],
        "global_ordinal_violations": quality.get(
            "global_ordinal_violations"
        ),
        "global_margin_violations": quality.get(
            "global_margin_violations"
        ),
        "gradient_nonzero": all(value > 0 for value in gradient_norms),
        "gradient_all_in_15_35pct": all(
            0.15 <= value <= 0.35
            for values in gradients.values()
            for value in values
        ),
        "gradient_ratio": {
            action: {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
            }
            for action, values in gradients.items()
        },
    }
    if mode == "shared_residual":
        magnitudes = quality["residual_action_magnitudes"]
        result.update({
            "residual_action_magnitudes": {
                action: magnitudes[index]
                for index, action in enumerate(ACTIONS)
            },
            "residual_max_grade_magnitude": max(
                value
                for values in quality["residual_magnitudes"]
                for value in values
            ),
            "residual_saturation_ratio": quality[
                "residual_saturation_ratio"
            ],
        })
    return result


def _comparison(candidate, reference):
    action_deltas = {
        action: (
            candidate["actions_at_best_common"][action]["coef"]
            - reference["actions_at_best_common"][action]["coef"]
        )
        for action in ACTIONS
    }
    return {
        "delta_macro_coef": (
            candidate["best_common_macro_coef"]
            - reference["best_common_macro_coef"]
        ),
        "delta_macro_mse_percent": 100.0 * (
            candidate["mse_at_best_common"]
            / reference["mse_at_best_common"] - 1.0
        ),
        "action_coef_deltas": action_deltas,
        "nonnegative_action_count": sum(
            value >= 0 for value in action_deltas.values()
        ),
    }


def make_decision(summaries, comparisons):
    independent = summaries["joint_independent"]
    hard = summaries["hard_shared"]
    residual = summaries["shared_residual"]
    hard_vs_ind = comparisons["hard_shared_vs_joint_independent"]
    residual_vs_ind = comparisons[
        "shared_residual_vs_joint_independent"
    ]
    residual_vs_hard = comparisons["shared_residual_vs_hard_shared"]

    mechanism_ok = (
        residual["effective_ordinal_violations"] == 0
        and residual["global_ordinal_violations"] == 0
        and residual["gradient_nonzero"]
        and residual["gradient_all_in_15_35pct"]
        and residual["residual_max_grade_magnitude"] > 0
        and residual["residual_saturation_ratio"] < 0.10
    )
    residual_pass = (
        residual_vs_ind["delta_macro_coef"] >= 0.5
        and residual_vs_hard["delta_macro_coef"] >= 0.3
        and residual_vs_ind["delta_macro_mse_percent"] <= 2.0
        and residual_vs_ind["nonnegative_action_count"] >= 3
        and mechanism_ok
    )
    hard_support = (
        hard_vs_ind["delta_macro_coef"] >= 0.5
        and hard_vs_ind["delta_macro_mse_percent"] <= 2.0
        and hard["effective_ordinal_violations"] == 0
        and hard["global_ordinal_violations"] == 0
        and hard["gradient_nonzero"]
    )

    if residual_pass:
        return {
            "status": "advance_shared_residual",
            "message": (
                "Shared Residual passes the short-screen thresholds; "
                "proceed to the longer seed-0 experiment before multiseed."
            ),
        }
    if residual_vs_ind["delta_macro_coef"] <= 0:
        return {
            "status": "stop_cross_action",
            "message": (
                "Shared Residual does not beat Joint Independent; stop "
                "the cross-action shared-quality direction."
            ),
        }
    if hard_support and residual_vs_hard["delta_macro_coef"] < 0.3:
        return {
            "status": "shared_order_only",
            "message": (
                "Shared ordering is supported, but action residuals are "
                "not justified; keep Hard Shared as the simpler candidate."
            ),
        }
    return {
        "status": "inconclusive",
        "message": (
            "The 20-epoch screen is inconclusive; do not start the full "
            "experiment or tune rho/weights yet."
        ),
    }


def write_epoch_csv(path, runs):
    fields = [
        "mode", "epoch", "global_step", "macro_coef", "macro_mse",
    ]
    for action in ACTIONS:
        fields.extend((f"{action}_coef", f"{action}_mse"))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for mode in MODES:
            for record in runs[mode]["records"]:
                row = {
                    "mode": mode,
                    "epoch": record["epoch"],
                    "global_step": record["global_step"],
                    "macro_coef": record["test"]["macro_coef"],
                    "macro_mse": record["test"]["macro_mse"],
                }
                for action in ACTIONS:
                    result = record["test"]["actions"][action]
                    row[f"{action}_coef"] = result["coef"]
                    row[f"{action}_mse"] = result["loss_x100"] / 100.0
                writer.writerow(row)


def write_report(path, summaries, comparisons, decision):
    lines = [
        "# Shared Ordered Quality 20-Epoch Screen",
        "",
        "主表使用每种模式自己的 best common checkpoint；同一行四动作来自同一 epoch。",
        "",
        "| Mode | Best common epoch | Macro Coef | Best Avg Coef | MSE |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        value = summaries[mode]
        lines.append(
            f"| {mode} | {value['best_common_epoch']} | "
            f"{value['best_common_macro_coef']:.4f} | "
            f"{value['best_macro_avg_coef']:.4f} | "
            f"{value['mse_at_best_common']:.6f} |"
        )
    lines.extend((
        "",
        "| Comparison | ΔMacro Coef | ΔMSE | Nonnegative actions |",
        "|---|---:|---:|---:|",
    ))
    for name, value in comparisons.items():
        lines.append(
            f"| {name} | {value['delta_macro_coef']:+.4f} | "
            f"{value['delta_macro_mse_percent']:+.2f}% | "
            f"{value['nonnegative_action_count']}/4 |"
        )
    lines.extend((
        "",
        "## Decision",
        "",
        f"**{decision['status']}** — {decision['message']}",
        "",
        "该判定只决定是否进入更长 seed-0 实验，不是论文最终结论。",
    ))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(root, args.expected_epochs)
    summaries = {
        mode: summarize_mode(mode, runs[mode]["records"])
        for mode in MODES
    }
    comparisons = {
        "hard_shared_vs_joint_independent": _comparison(
            summaries["hard_shared"], summaries["joint_independent"]
        ),
        "shared_residual_vs_joint_independent": _comparison(
            summaries["shared_residual"],
            summaries["joint_independent"],
        ),
        "shared_residual_vs_hard_shared": _comparison(
            summaries["shared_residual"], summaries["hard_shared"]
        ),
    }
    decision = make_decision(summaries, comparisons)
    report = {
        "protocol": {
            "actions": ACTIONS,
            "seed": 0,
            "joint_epochs": args.expected_epochs,
            "primary_checkpoint": "best common macro",
        },
        "modes": summaries,
        "comparisons": comparisons,
        "decision": decision,
    }
    (output_dir / "screen_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_epoch_csv(output_dir / "screen_epoch_metrics.csv", runs)
    write_report(
        output_dir / "screen_report.md",
        summaries,
        comparisons,
        decision,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
