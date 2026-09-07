#!/usr/bin/env python3
"""Create the train-only fixed audit IDs required by historical Stage C."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def select_audit_ids(rows):
    rows = sorted(rows)
    values = np.asarray([value for _, value in rows], dtype=np.float64)
    thresholds = np.quantile(values, (0.25, 0.50, 0.75)).tolist()
    buckets = {grade: [] for grade in range(4)}
    for sample_id, value in rows:
        grade = int(np.searchsorted(thresholds, value, side="right"))
        buckets[grade].append(sample_id)
    selected = []
    for grade in range(4):
        selected.extend(buckets[grade][:8])
    if len(selected) < 32:
        used = set(selected)
        selected.extend(
            sample_id for sample_id, _ in rows if sample_id not in used
        )
        selected = selected[:32]
    if len(selected) != 32:
        raise RuntimeError("CMSR_HISTORICAL_AUDIT_SAMPLE_COUNT_TOO_SMALL")
    return thresholds, selected


def main():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from datasets import read_labels

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        thresholds, selected = select_audit_ids(read_labels(task, True))
        payload = {
            "task": task,
            "source_split": "official_train_only",
            "selection": "normalized_label_quartiles_then_lexicographic_id",
            "per_grade": 8,
            "thresholds": thresholds,
            "sample_ids": selected,
            "sample_ids_hash": hashlib.sha256(
                "\n".join(selected).encode("utf-8")
            ).hexdigest(),
            "labels_used_for_diagnostic_selection_only": True,
        }
        (output / "audit_ids_{}.json".format(task)).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print("CMSR_HISTORICAL_AUDIT_IDS_PASS")


if __name__ == "__main__":
    main()
