#!/usr/bin/env python3
"""Validate and tabulate repaired CMSR pretrain manifests."""

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_cmsr import _load_checkpoint, validate_pretrain_manifest


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        for task in TASKS:
            path = (
                Path(args.root) / "seed{}".format(seed)
                / "pretrain" / task / "cmsr_pretrain_final.pt"
            )
            checkpoint = _load_checkpoint(path)
            manifest = validate_pretrain_manifest(
                checkpoint, task, seed, feats=2, pretrain_epochs=50
            )
            rows.append({
                "seed": seed, "task": task, "passed": True,
                "checkpoint": str(path),
                "source_commit": manifest["source_commit"],
                "pretrain_config_hash": manifest["pretrain_config_hash"],
                "optimizer_config_hash": manifest["optimizer_config_hash"],
                "scheduler_config_hash": manifest["scheduler_config_hash"],
                "initial_pamfn_hash": manifest["initial_pamfn_hash"],
                "initial_score_head_hash": manifest[
                    "initial_score_head_hash"
                ],
                "test_access_count": manifest["test_access_count"],
            })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("CMSR_PRETRAIN_MANIFEST_AUDIT_PASS")


if __name__ == "__main__":
    main()
