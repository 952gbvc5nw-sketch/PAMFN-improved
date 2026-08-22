#!/usr/bin/env python
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ACTIONS = ("TES", "PCS", "Ball")
SIGNALS = (
    ("entropy", "normalized_entropy", 1.0, 0.15, 1.10),
    ("inverse_margin", "prototype_margin", -1.0, 0.15, 1.10),
    (
        "boundary_proximity", "normalized_boundary_distance",
        -1.0, 0.10, 1.05,
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze ordered-prototype uncertainty diagnostics"
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate sample IDs: {path}")
    action_values = {row["action"] for row in rows}
    if len(action_values) != 1:
        raise ValueError(f"mixed actions: {path}")
    numeric_names = (
        "label", "prediction", "absolute_error", "normalized_entropy",
        "max_probability", "prototype_margin", "boundary_distance",
        "normalized_boundary_distance",
    )
    values = {
        name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        for name in numeric_names
    }
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError(f"non-finite diagnostic value: {path}")
    return next(iter(action_values)), values


def _spearman(first, second):
    value, _ = spearmanr(first, second)
    return float(value)


def _group_ratio(signal, error):
    lower = np.quantile(signal, 0.25)
    upper = np.quantile(signal, 0.75)
    low_error = float(np.mean(error[signal <= lower]))
    high_error = float(np.mean(error[signal >= upper]))
    return high_error / max(low_error, 1e-12), low_error, high_error


def bootstrap_interval(signal, error, statistic, samples, seed):
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(samples):
        indices = rng.randint(0, len(error), size=len(error))
        value = statistic(signal[indices], error[indices])
        if math.isfinite(value):
            values.append(value)
    if not values:
        return [float("nan"), float("nan")]
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def analyze_action(action, values, bootstrap, seed):
    error = values["absolute_error"]
    result = {
        "action": action,
        "samples": int(len(error)),
        "coef": _spearman(values["prediction"], values["label"]) * 100.0,
        "mse": float(np.mean(
            (values["prediction"] - values["label"]) ** 2
        )),
        "mae": float(np.mean(error)),
        "grade_accuracy": None,
        "signals": {},
    }
    for offset, (name, field, direction, rho_min, ratio_min) in enumerate(
            SIGNALS):
        signal = direction * values[field]
        rho = _spearman(signal, error)
        ratio, low_error, high_error = _group_ratio(signal, error)
        interval = bootstrap_interval(
            signal, error, _spearman, bootstrap, seed + offset
        )
        supported = (
            rho >= rho_min
            and ratio >= ratio_min
            and interval[0] > 0.0
        )
        result["signals"][name] = {
            "error_spearman": rho,
            "spearman_ci95": interval,
            "high_vs_low_error_ratio": ratio,
            "low_quartile_mae": low_error,
            "high_quartile_mae": high_error,
            "rho_threshold": rho_min,
            "ratio_threshold": ratio_min,
            "supported": supported,
        }
    # Entropy and top-two margin are derived from the same probability
    # vector, so they must not count as two independent votes. Entropy is
    # the pre-registered primary uncertainty signal; margin and target-side
    # boundary proximity are mechanism diagnostics only.
    result["primary_entropy_supported"] = result["signals"][
        "entropy"
    ]["supported"]
    result["passes"] = result["primary_entropy_supported"]
    return result


def write_report(path, actions, decision):
    lines = [
        "# Ordered Quality Uncertainty 诊断短筛选",
        "",
        "该筛选只验证 uncertainty 是否是误差信号，不改变模型训练或原论文评价协议。",
        "",
        "| 动作 | SRCC | MSE | Entropy ρ | Entropy CI95 | Entropy ratio | Margin ρ | Boundary ρ | 主门槛 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for action in ACTIONS:
        value = actions[action]
        entropy = value["signals"]["entropy"]
        margin = value["signals"]["inverse_margin"]
        boundary = value["signals"]["boundary_proximity"]
        lines.append(
            f"| {action} | {value['coef']:.3f} | {value['mse']:.6f} | "
            f"{entropy['error_spearman']:+.3f} | "
            f"[{entropy['spearman_ci95'][0]:+.3f}, {entropy['spearman_ci95'][1]:+.3f}] | "
            f"{entropy['high_vs_low_error_ratio']:.3f} | "
            f"{margin['error_spearman']:+.3f} | "
            f"{boundary['error_spearman']:+.3f} | "
            f"{'通过' if value['passes'] else '失败'} |"
        )
    lines.extend((
        "",
        "## 判定",
        "",
        f"- 状态：`{decision['status']}`",
        f"- 通过动作：{decision['passed_action_count']}/3",
        f"- FIS-V覆盖：{decision['fisv_supported']}",
        f"- RG覆盖：{decision['rg_supported']}",
        f"- 说明：{decision['message']}",
    ))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.bootstrap < 100:
        raise ValueError("--bootstrap must be at least 100")
    input_paths = [Path(value) for value in args.inputs]
    loaded = {}
    for path in input_paths:
        action, values = read_rows(path)
        if action in loaded:
            raise ValueError(f"duplicate action input: {action}")
        loaded[action] = values
    if tuple(action for action in ACTIONS if action in loaded) != ACTIONS:
        raise ValueError("inputs must contain TES PCS Ball")

    actions = {
        action: analyze_action(
            action, loaded[action], args.bootstrap, args.seed + index * 10
        )
        for index, action in enumerate(ACTIONS)
    }
    passed = [action for action in ACTIONS if actions[action]["passes"]]
    fisv_supported = any(action in passed for action in ("TES", "PCS"))
    rg_supported = "Ball" in passed
    advance = len(passed) >= 2 and fisv_supported and rg_supported
    decision = {
        "status": (
            "advance_uncertainty_model" if advance
            else "stop_uncertainty_direction"
        ),
        "passed_actions": passed,
        "passed_action_count": len(passed),
        "fisv_supported": fisv_supported,
        "rg_supported": rg_supported,
        "message": (
            "Uncertainty is a cross-domain error signal; implement the "
            "minimal uncertainty-aware ordered objective next."
            if advance else
            "Uncertainty is not consistent across FIS-V and RG; do not "
            "add a learned uncertainty module."
        ),
    }
    report = {
        "protocol": {
            "actions": ACTIONS,
            "seed": args.seed,
            "bootstrap": args.bootstrap,
            "action_pass_rule": (
                "entropy rho>=0.15, high/low MAE ratio>=1.10, and "
                "bootstrap CI95 lower bound>0"
            ),
            "screen_pass_rule": (
                "at least 2 actions including Ball and one of TES/PCS"
            ),
        },
        "actions": actions,
        "decision": decision,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "uncertainty_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "uncertainty_summary.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        fields = [
            "action", "samples", "coef", "mse", "mae",
            "entropy_rho", "entropy_ratio", "margin_rho",
            "margin_ratio", "boundary_rho", "boundary_ratio",
            "entropy_ci95_low", "entropy_ci95_high", "passes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for action in ACTIONS:
            value = actions[action]
            writer.writerow({
                "action": action,
                "samples": value["samples"],
                "coef": value["coef"],
                "mse": value["mse"],
                "mae": value["mae"],
                "entropy_rho": value["signals"]["entropy"]["error_spearman"],
                "entropy_ratio": value["signals"]["entropy"]["high_vs_low_error_ratio"],
                "margin_rho": value["signals"]["inverse_margin"]["error_spearman"],
                "margin_ratio": value["signals"]["inverse_margin"]["high_vs_low_error_ratio"],
                "boundary_rho": value["signals"]["boundary_proximity"]["error_spearman"],
                "boundary_ratio": value["signals"]["boundary_proximity"]["high_vs_low_error_ratio"],
                "entropy_ci95_low": value["signals"]["entropy"]["spearman_ci95"][0],
                "entropy_ci95_high": value["signals"]["entropy"]["spearman_ci95"][1],
                "passes": value["passes"],
            })
    write_report(output_dir / "uncertainty_report.md", actions, decision)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
