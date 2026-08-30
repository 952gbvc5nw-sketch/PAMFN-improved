"""Audit whether legacy mini-batches support ordinal contrastive anchors.

This stage reads training labels only.  It deliberately performs no model
forward and does not inspect test labels.  The shuffled batch order is fixed
with an explicit seed so the audit is reproducible and independent of any
later model initialisation.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(REPO_ROOT))

from datasets import get_train_quality_thresholds, read_labels  # noqa: E402


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _grades_for_task(task, num_grades):
    labels = np.asarray(
        [value for _, value in read_labels(task, True)],
        dtype=np.float64,
    )
    thresholds = np.asarray(
        get_train_quality_thresholds(task, num_grades),
        dtype=np.float64,
    )
    # Match torch.bucketize(..., right=False) used by PAMFN exactly.
    grades = np.searchsorted(thresholds, labels, side="left")
    return labels, thresholds, grades.astype(np.int64)


def _batch_statistics(task, batch_id, grades):
    size = int(grades.size)
    same = grades[:, None] == grades[None, :]
    np.fill_diagonal(same, False)
    different = grades[:, None] != grades[None, :]
    has_positive = same.any(axis=1)
    has_negative = different.any(axis=1)
    valid = has_positive & has_negative

    gap_counts = {}
    for gap in range(1, 4):
        gap_counts[gap] = int(
            (np.abs(grades[:, None] - grades[None, :]) == gap).sum()
        )
    return {
        "task": task,
        "batch": batch_id,
        "batch_size": size,
        "valid_anchor_count": int(valid.sum()),
        "valid_anchor_ratio": float(valid.mean()) if size else 0.0,
        "invalid_anchor_count": int((~valid).sum()),
        "invalid_anchor_ratio": float((~valid).mean()) if size else 0.0,
        "no_positive_anchor_count": int((~has_positive).sum()),
        "no_positive_anchor_ratio": (
            float((~has_positive).mean()) if size else 0.0
        ),
        "no_negative_anchor_count": int((~has_negative).sum()),
        "no_negative_anchor_ratio": (
            float((~has_negative).mean()) if size else 0.0
        ),
        "no_valid_anchor": int(not valid.any()),
        "same_grade_ordered_pairs": int(same.sum()),
        "different_grade_ordered_pairs": int(different.sum()),
        "gap1_ordered_pairs": gap_counts[1],
        "gap2_ordered_pairs": gap_counts[2],
        "gap3_ordered_pairs": gap_counts[3],
        "gap1_batch_covered": int(gap_counts[1] > 0),
        "gap2_batch_covered": int(gap_counts[2] > 0),
        "gap3_batch_covered": int(gap_counts[3] > 0),
        "gap1_anchor_count": int((
            np.abs(grades[:, None] - grades[None, :]) == 1
        ).any(axis=1).sum()),
        "gap2_anchor_count": int((
            np.abs(grades[:, None] - grades[None, :]) == 2
        ).any(axis=1).sum()),
        "gap3_anchor_count": int((
            np.abs(grades[:, None] - grades[None, :]) == 3
        ).any(axis=1).sum()),
        "grade0": int((grades == 0).sum()),
        "grade1": int((grades == 1).sum()),
        "grade2": int((grades == 2).sum()),
        "grade3": int((grades == 3).sum()),
    }


def audit_task(task, batch_size, seed, num_grades):
    labels, thresholds, grades = _grades_for_task(task, num_grades)
    # Reproduce the Legacy RandomSampler code path: global torch RNG,
    # shuffle=True, no private generator, and no class balancing.
    torch.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(grades)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    rows = []
    for batch_id, (batch_grades,) in enumerate(loader):
        rows.append(_batch_statistics(
            task, batch_id, batch_grades.numpy()
        ))

    total = sum(row["batch_size"] for row in rows)
    valid = sum(row["valid_anchor_count"] for row in rows)
    summary = {
        "task": task,
        "samples": int(len(labels)),
        "batches": len(rows),
        "valid_anchor_count": valid,
        "valid_anchor_ratio": valid / total,
        "invalid_anchor_ratio": 1.0 - valid / total,
        "no_positive_anchor_ratio": sum(
            row["no_positive_anchor_count"] for row in rows
        ) / total,
        "no_negative_anchor_ratio": sum(
            row["no_negative_anchor_count"] for row in rows
        ) / total,
        "no_valid_batch_count": sum(
            row["no_valid_anchor"] for row in rows
        ),
        "no_valid_batch_ratio": sum(
            row["no_valid_anchor"] for row in rows
        ) / len(rows),
        "gap1_ordered_pairs": sum(
            row["gap1_ordered_pairs"] for row in rows
        ),
        "gap2_ordered_pairs": sum(
            row["gap2_ordered_pairs"] for row in rows
        ),
        "gap3_ordered_pairs": sum(
            row["gap3_ordered_pairs"] for row in rows
        ),
        "q25": float(thresholds[0]),
        "q50": float(thresholds[1]),
        "q75": float(thresholds[2]),
    }
    for gap in (1, 2, 3):
        summary[f"gap{gap}_batch_coverage"] = sum(
            row[f"gap{gap}_batch_covered"] for row in rows
        ) / len(rows)
        summary[f"gap{gap}_anchor_coverage"] = sum(
            row[f"gap{gap}_anchor_count"] for row in rows
        ) / total
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="reports/pcocr")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_grades", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("--batch_size must be at least 2")
    if args.num_grades != 4:
        parser.error("PC-OCR stage 0 is frozen to four grades")

    output = Path(args.output_dir)
    batch_rows = []
    summaries = []
    for task in TASKS:
        rows, summary = audit_task(
            task, args.batch_size, args.seed, args.num_grades
        )
        batch_rows.extend(rows)
        summaries.append(summary)

    total_samples = sum(row["samples"] for row in summaries)
    total_valid = sum(row["valid_anchor_count"] for row in summaries)
    total_batches = sum(row["batches"] for row in summaries)
    total_empty = sum(row["no_valid_batch_count"] for row in summaries)
    gates = {
        "overall_valid_anchor_ratio_ge_0p70": (
            total_valid / total_samples >= 0.70
        ),
        "each_task_valid_anchor_ratio_ge_0p50": all(
            row["valid_anchor_ratio"] >= 0.50 for row in summaries
        ),
        "each_task_no_valid_batch_ratio_le_0p10": all(
            row["no_valid_batch_ratio"] <= 0.10 for row in summaries
        ),
        "each_task_all_grade_gaps_observed": all(
            row[f"gap{gap}_ordered_pairs"] > 0
            for row in summaries for gap in (1, 2, 3)
        ),
    }
    passed = all(gates.values())
    decision = (
        "PCOCR_PAIR_COVERAGE_PASS"
        if passed else "PCOCR_PAIR_COVERAGE_FAIL"
    )
    gate = {
        "decision": decision,
        "passed": passed,
        "audit_only": True,
        "test_labels_read": False,
        "model_forward_calls": 0,
        "sampler": "legacy_dataloader_random_sampler_global_seed",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "num_grades": args.num_grades,
        "overall_valid_anchor_ratio": total_valid / total_samples,
        "overall_no_valid_batch_ratio": total_empty / total_batches,
        "gates": gates,
        "tasks": summaries,
    }

    batch_fields = list(batch_rows[0])
    summary_fields = list(summaries[0])
    _write_csv(output / "pair_coverage_by_batch.csv", batch_rows, batch_fields)
    _write_csv(output / "pair_coverage_per_task.csv", summaries, summary_fields)
    output.mkdir(parents=True, exist_ok=True)
    (output / "pair_coverage_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    print(decision)
    print(json.dumps(gate, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
