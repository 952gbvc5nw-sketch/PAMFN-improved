#!/usr/bin/env python3
"""Validate the fixed Ball/Clubs two-step CMSR component smoke test."""

import argparse
import json
from pathlib import Path

import numpy as np


TASKS = ("Ball", "Clubs")
MODES = ("joint", "pcgrad", "norm_cap", "spca")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for task in TASKS:
        initial_hashes = set()
        for mode in MODES:
            folder = root / mode / task
            path = folder / "stage_c_result.json"
            if not path.exists():
                failures.append("missing:{}:{}".format(task, mode))
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
            history = [
                json.loads(line) for line in (
                    folder / "stage_c_history.jsonl"
                ).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            numeric = []
            for row in history:
                numeric.extend(
                    float(row[name]) for name in (
                        "score_loss", "recovery_loss", "raw_norm_ratio",
                        "used_norm_ratio", "test_coef",
                    )
                )
            if not np.isfinite(numeric).all():
                failures.append("nonfinite:{}:{}".format(task, mode))
            if value.get("smoke_optimizer_steps") != 2:
                failures.append("steps:{}:{}".format(task, mode))
            if not (folder / "best_coef.pt").exists():
                failures.append("checkpoint:{}:{}".format(task, mode))
            if value.get("checkpoint_reload_max_metric_difference", 1.0) > 1e-8:
                failures.append("reload_mismatch:{}:{}".format(task, mode))
            initial_hashes.add(value.get("initial_pamfn_hash"))
            if mode == "joint" and (
                    value["projection_trigger_rate"] != 0
                    or value["cap_trigger_rate"] != 0):
                failures.append("joint_control_leak:" + task)
            if mode == "pcgrad" and value["cap_trigger_rate"] != 0:
                failures.append("pcgrad_cap_leak:" + task)
            if mode == "norm_cap" and value["projection_trigger_rate"] != 0:
                failures.append("cap_projection_leak:" + task)
            if mode in ("norm_cap", "spca") and (
                    value["max_used_norm_ratio"] > 0.5 + 1e-6):
                failures.append("cap_violation:{}:{}".format(task, mode))
            rows.append({
                "task": task,
                "mode": mode,
                "initial_pamfn_hash": value.get("initial_pamfn_hash"),
                "projection_trigger_rate": value["projection_trigger_rate"],
                "cap_trigger_rate": value["cap_trigger_rate"],
                "raw_norm_ratio": value["raw_norm_ratio"],
                "used_norm_ratio": value["used_norm_ratio"],
            })
        if len(initial_hashes) != 1:
            failures.append("initialization_mismatch:" + task)
    decision = (
        "CMSR_SCORE_PRIORITY_SMOKE_PASS"
        if not failures else "CMSR_SCORE_PRIORITY_SMOKE_FAIL"
    )
    gate = {"decision": decision, "failures": failures, "rows": rows}
    (output / "smoke_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    (output / "smoke_test.md").write_text(
        "# CMSR score-priority smoke\n\n`{}`\n\n{}\n".format(
            decision,
            "No failures." if not failures else "\n".join(failures),
        ),
        encoding="utf-8",
    )
    print(decision)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
