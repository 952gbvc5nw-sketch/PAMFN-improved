#!/usr/bin/env python3
"""Verify that the historical CMSR training core is byte-exact."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_COMMIT = "e1683f5e2d94885914c4968ccbfebfea0ec03e57"
CORE_FILES = (
    "datasets.py",
    "main.py",
    "models/cmsr.py",
    "models/pamfn.py",
    "pipeline.py",
    "pipeline_cmsr.py",
    "pipeline_cmsr_score_priority.py",
    "utils/reproducibility.py",
)


def git(*args):
    completed = subprocess.run(
        ("git",) + args, cwd=str(ROOT), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    return completed.stdout.strip()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalized_source(value):
    # Git may check text files out as CRLF on Windows and LF on Linux.
    return value.replace(b"\r\n", b"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    git("merge-base", "--is-ancestor", HISTORICAL_COMMIT, "HEAD")
    rows = []
    mismatches = []
    for relative in CORE_FILES:
        historical = subprocess.check_output(
            ("git", "show", "{}:{}".format(HISTORICAL_COMMIT, relative)),
            cwd=str(ROOT),
        )
        current = (ROOT / relative).read_bytes()
        matched = normalized_source(current) == normalized_source(historical)
        rows.append({
            "path": relative,
            "historical_sha256": digest(historical),
            "current_sha256": digest(current),
            "historical_normalized_sha256": digest(
                normalized_source(historical)
            ),
            "current_normalized_sha256": digest(normalized_source(current)),
            "matched": matched,
        })
        if not matched:
            mismatches.append(relative)
    payload = {
        "decision": (
            "CMSR_HISTORICAL_SOURCE_PASS" if not mismatches
            else "CMSR_HISTORICAL_SOURCE_MISMATCH"
        ),
        "historical_commit": HISTORICAL_COMMIT,
        "experiment_commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "core_files": rows,
        "mismatches": mismatches,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(payload["decision"])
    print(output)
    if mismatches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
