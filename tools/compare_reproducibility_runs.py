#!/usr/bin/env python
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def _predictions(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return np.asarray([
            float(row["prediction"])
            for row in csv.DictReader(handle)
    ])


def _without_runtime(value):
    if isinstance(value, dict):
        return {
            key: _without_runtime(item)
            for key, item in value.items()
            if key not in (
                "time", "training_time", "peak_cuda_memory_bytes",
                "config_hash",
            )
        }
    if isinstance(value, list):
        return [_without_runtime(item) for item in value]
    return value


def _history(path):
    return [
        _without_runtime(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--atol", type=float, default=1e-7)
    args = parser.parse_args()
    first, second = Path(args.run_a), Path(args.run_b)
    trace_a = json.loads((first / "fairness_trace.json").read_text())
    trace_b = json.loads((second / "fairness_trace.json").read_text())
    prediction_a = _predictions(first / "final_test_predictions.csv")
    prediction_b = _predictions(second / "final_test_predictions.csv")
    maximum = float(np.max(np.abs(prediction_a - prediction_b)))
    checks = {
        "fairness_trace": trace_a == trace_b,
        "validation_history": _history(first / "validation_history.jsonl") == _history(second / "validation_history.jsonl"),
        "best_epoch": trace_a.get("best_validation_epoch") == trace_b.get("best_validation_epoch"),
        "checkpoint_state": trace_a.get("best_checkpoint_state_hash") == trace_b.get("best_checkpoint_state_hash"),
        "prediction_tolerance": maximum <= args.atol,
    }
    # Wall-clock training time is diagnostic and intentionally excluded.
    checks["fairness_trace"] = (
        _without_runtime(trace_a) == _without_runtime(trace_b)
    )
    print(json.dumps({
        "checks": checks,
        "maximum_prediction_absolute_difference": maximum,
        "tolerance": args.atol,
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
