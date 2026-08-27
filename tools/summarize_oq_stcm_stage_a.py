#!/usr/bin/env python
"""Summarize six-task OQ-STCM Legacy Stage-A results."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from datasets import read_labels
from tools.run_oq_stcm_stage_a_task import METHODS


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_state(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict) and "state_dict" in value:
        return value["state_dict"]
    return value


def prototype_diagnostics(result):
    if result["method"] not in (
            "ordered", "ordered_sparse_unguided", "oq_stcm"):
        return {}
    state = load_state(result["checkpoint"])
    prototypes = F.normalize(
        state["quality_prototypes"].float(), dim=1
    )
    axis = F.normalize(state["quality_axis"].float(), dim=0)
    positions = prototypes @ axis
    gaps = positions[1:] - positions[:-1]
    similarity = prototypes @ prototypes.t()
    mask = ~torch.eye(prototypes.shape[0], dtype=torch.bool)
    values = {
        "prototype_max_cosine": float(similarity[mask].max()),
        "prototype_order_violations": int((gaps <= 0).sum()),
        "prototype_margin_violations": int((gaps < 0.1).sum()),
    }
    for index, position in enumerate(positions):
        values[f"prototype_position_{index}"] = float(position)
    for index, gap in enumerate(gaps):
        values[f"prototype_gap_{index}_{index + 1}"] = float(gap)
    return values


def test_label_std(action):
    labels = [
        float(label) for _, label in read_labels(action, is_train=False)
    ]
    return float(np.std(labels))


def load_runs(root):
    runs = {}
    rows = []
    commits = set()
    finalizer_commits = set()
    fingerprints = set()
    for action in ACTIONS:
        gt_std = test_label_std(action)
        for method in METHODS:
            path = root / action / method / "run_result.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing run result: {path}")
            result = read_json(path)
            expected = (action, method, 0, "complete")
            observed = (
                result.get("action"), result.get("method"),
                result.get("seed"), result.get("status"),
            )
            if observed != expected:
                raise ValueError(
                    f"run identity mismatch: {path}: {observed} != {expected}"
                )
            if not Path(result["checkpoint"]).is_file():
                raise FileNotFoundError(
                    f"checkpoint unavailable: {result['checkpoint']}"
                )
            commits.add(result["git_commit"])
            finalizer_commits.add(
                result.get("finalizer_git_commit", result["git_commit"])
            )
            fingerprints.add(result.get("source_fingerprint"))
            result["test_label_std"] = gt_std
            result["prediction_std_ratio"] = (
                result["best_epoch_prediction_std"] / gt_std
                if gt_std > 0 else math.nan
            )
            result.update(prototype_diagnostics(result))
            runs[(action, method)] = result
            row = {
                key: value for key, value in result.items()
                if not isinstance(value, (dict, list))
            }
            for prefix in ("best_epoch_cue", "last_epoch_cue"):
                for key, value in result.get(prefix, {}).items():
                    row[f"{prefix}_{key}"] = value
            rows.append(row)
    if None in fingerprints or len(fingerprints) != 1:
        raise ValueError(
            f"mixed experiment source fingerprints: {sorted(fingerprints)}"
        )
    provenance = {
        "training_git_commits": sorted(commits),
        "finalizer_git_commits": sorted(finalizer_commits),
        "source_fingerprint": next(iter(fingerprints)),
    }
    return runs, rows, provenance


def mean(runs, method, field, actions=ACTIONS):
    return statistics.fmean(
        float(runs[(action, method)][field]) for action in actions
    )


def deltas(runs, candidate, reference, field):
    return [
        float(runs[(action, candidate)][field])
        - float(runs[(action, reference)][field])
        for action in ACTIONS
    ]


def comparison(runs, candidate, reference):
    best = deltas(runs, candidate, reference, "best_coef")
    average = deltas(runs, candidate, reference, "best_avg_coef")
    return {
        "candidate": candidate,
        "reference": reference,
        "macro_delta_best_coef": statistics.fmean(best),
        "macro_delta_best_avg_coef": statistics.fmean(average),
        "median_delta_best_coef": statistics.median(best),
        "best_nondecline_count": sum(value >= 0 for value in best),
        "avg_nondecline_count": sum(value >= 0 for value in average),
    }


def build_gate(runs, provenance):
    versus_base = comparison(runs, "oq_stcm", "base")
    versus_ordered = comparison(runs, "oq_stcm", "ordered")
    versus_unguided = comparison(
        runs, "oq_stcm", "ordered_sparse_unguided"
    )
    sparse_versus_dense = comparison(runs, "sparse", "dense")
    base_mse = mean(runs, "base", "formal_mse_at_best_coef")
    oq_mse = mean(runs, "oq_stcm", "formal_mse_at_best_coef")
    mse_ratio = oq_mse / base_mse if base_mse > 0 else math.inf

    ordered_delta = {
        action: runs[(action, "oq_stcm")]["best_coef"]
        - runs[(action, "ordered")]["best_coef"]
        for action in ACTIONS
    }
    removed_task = max(ordered_delta, key=ordered_delta.get)
    remaining = [action for action in ACTIONS if action != removed_task]
    leave_one_out = statistics.fmean(
        ordered_delta[action] for action in remaining
    )

    base_severe = {
        action for action in ACTIONS
        if runs[(action, "base")]["prediction_std_ratio"] < 0.1
    }
    oq_severe = {
        action for action in ACTIONS
        if runs[(action, "oq_stcm")]["prediction_std_ratio"] < 0.1
    }
    new_severe = sorted(oq_severe - base_severe)

    gates = {
        "versus_base": (
            versus_base["macro_delta_best_coef"] >= 0.5
            and versus_base["macro_delta_best_avg_coef"] >= 0.3
            and versus_base["best_nondecline_count"] >= 4
            and versus_base["avg_nondecline_count"] >= 4
            and versus_base["median_delta_best_coef"] >= 0
        ),
        "versus_ordered": (
            versus_ordered["macro_delta_best_coef"] >= 0.3
            and versus_ordered["macro_delta_best_avg_coef"] >= 0.2
            and versus_ordered["best_nondecline_count"] >= 4
            and versus_ordered["avg_nondecline_count"] >= 4
        ),
        "versus_unguided": (
            versus_unguided["macro_delta_best_coef"] >= 0.2
            and versus_unguided["macro_delta_best_avg_coef"] >= 0
            and versus_unguided["best_nondecline_count"] >= 3
            and versus_unguided["median_delta_best_coef"] >= 0
        ),
        "sparse_versus_dense": (
            sparse_versus_dense["macro_delta_best_coef"] >= 0.2
            and sparse_versus_dense["macro_delta_best_avg_coef"] >= 0
            and sparse_versus_dense["best_nondecline_count"] >= 3
        ),
        "mse_guard": mse_ratio <= 1.02,
        "leave_largest_gain_out": leave_one_out >= 0,
        "no_new_severe_score_collapse": not new_severe,
    }
    passed = all(gates.values())
    return {
        "decision": (
            "OQ_STCM_STAGE_A_PASS" if passed
            else "OQ_STCM_STAGE_A_REJECT"
        ),
        "passed": passed,
        "provenance": provenance,
        "complete_runs": len(ACTIONS) * len(METHODS),
        "comparisons": {
            "oq_stcm_vs_base": versus_base,
            "oq_stcm_vs_ordered": versus_ordered,
            "oq_stcm_vs_ordered_sparse_unguided": versus_unguided,
            "sparse_vs_dense": sparse_versus_dense,
        },
        "mse": {
            "base_macro": base_mse,
            "oq_stcm_macro": oq_mse,
            "ratio": mse_ratio,
        },
        "robustness": {
            "largest_gain_task_removed": removed_task,
            "remaining_five_macro_delta_vs_ordered": leave_one_out,
            "base_severe_collapse_tasks": sorted(base_severe),
            "oq_stcm_severe_collapse_tasks": sorted(oq_severe),
            "new_severe_collapse_tasks": new_severe,
        },
        "gates": gates,
    }


def macro_rows(runs):
    rows = []
    for method in METHODS:
        rows.append({
            "method": method,
            "macro_best_coef": mean(runs, method, "best_coef"),
            "macro_best_avg_coef": mean(
                runs, method, "best_avg_coef"
            ),
            "macro_mse_at_best_coef": mean(
                runs, method, "formal_mse_at_best_coef"
            ),
            "macro_prediction_std_ratio": mean(
                runs, method, "prediction_std_ratio"
            ),
        })
    return rows


def write_markdown(path, gate, macros):
    macro_by_method = {row["method"]: row for row in macros}
    lines = [
        "# OQ-STCM Stage A Seed 0",
        "",
        f"Decision: `{gate['decision']}`",
        "",
        "| Method | Macro Best | Macro Best Avg | Macro MSE |",
        "|---|---:|---:|---:|",
    ]
    for method in METHODS:
        row = macro_by_method[method]
        lines.append(
            f"| {method} | {row['macro_best_coef']:.2f} | "
            f"{row['macro_best_avg_coef']:.2f} | "
            f"{row['macro_mse_at_best_coef']:.6f} |"
        )
    lines.extend(["", "## Gates", ""])
    for name, passed in gate["gates"].items():
        lines.append(f"- {name}: {'PASS' if passed else 'FAIL'}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.input_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    runs, rows, provenance = load_runs(root)
    macros = macro_rows(runs)
    comparisons = [
        comparison(runs, "oq_stcm", reference)
        for reference in (
            "base", "dense", "sparse", "ordered",
            "ordered_sparse_unguided",
        )
    ]
    comparisons.append(comparison(runs, "sparse", "dense"))
    gate = build_gate(runs, provenance)

    write_csv(output / "stage_a_per_task.csv", rows)
    write_csv(output / "stage_a_macro.csv", macros)
    write_csv(output / "stage_a_comparisons.csv", comparisons)
    write_json(output / "stage_a_gate.json", gate)
    write_markdown(output / "stage_a_summary.md", gate, macros)
    print(gate["decision"])
    print(json.dumps(gate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
