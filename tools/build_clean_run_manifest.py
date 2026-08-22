#!/usr/bin/env python
import argparse
import json
from pathlib import Path

import yaml


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "coral", "unordered", "ordered")


def _entry(task, method, directory):
    metrics = directory / "final_test_metrics.json"
    checkpoint = directory / "best_validation_srcc.pt"
    trace_path = directory / "fairness_trace.json"
    status = "success" if all(
        value.exists() for value in (metrics, checkpoint, trace_path)
    ) else "failed_or_incomplete"
    result = {
        "task": task, "method": method, "seed": 0,
        "status": status, "output_dir": str(directory),
        "checkpoint": str(checkpoint),
    }
    if trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        result.update({
            "git_commit": trace.get("git_commit"),
            "config_hash": trace.get("config_hash"),
            "best_validation_epoch": trace.get(
                "best_validation_epoch"
            ),
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_root", required=True)
    parser.add_argument(
        "--legacy_coral_root", default="results/coral_legacy_seed0"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    clean_root = Path(args.clean_root)
    legacy_root = Path(args.legacy_coral_root)
    clean = [
        _entry(task, method, clean_root / task / method)
        for task in ACTIONS for method in METHODS
    ]
    legacy = []
    for task in ACTIONS:
        directory = legacy_root / task
        checkpoint = directory / f"{task}_coral_seed0.pth"
        log = directory / f"{task}_coral_seed0.log"
        legacy.append({
            "task": task, "method": "coral", "seed": 0,
            "protocol": "legacy",
            "status": (
                "success" if checkpoint.exists() and log.exists()
                else "failed_or_incomplete"
            ),
            "checkpoint": str(checkpoint), "result_log": str(log),
        })
    payload = {
        "version": 1, "protocol": "clean",
        "clean_runs": clean, "legacy_coral_runs": legacy,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
