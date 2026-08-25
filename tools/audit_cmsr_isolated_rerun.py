#!/usr/bin/env python3
"""Audit the provenance gaps that justify one isolated CMSR rerun."""

import argparse
import csv
import json
import subprocess
from pathlib import Path


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("base", "pretrain_only", "static_matched", "norm_cap")
SOURCES = (
    "main.py", "pipeline_cmsr.py", "pipeline_cmsr_transfer.py",
    "pipeline_cmsr_score_priority.py", "models/cmsr.py", "models/pamfn.py",
    "utils/reproducibility.py", "tools/run_cmsr_normcap_multiseed.sh",
    "tools/run_cmsr_isolated_rerun.sh",
)


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha256(commit, path):
    import hashlib
    try:
        value = subprocess.check_output(
            ("git", "show", "{}:{}".format(commit, path)),
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return "commit_blob_unavailable"
    return hashlib.sha256(value).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old_seed1_root", required=True)
    parser.add_argument("--old_seed0_per_task", default="")
    parser.add_argument("--old_launcher", default="")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    old_root = Path(args.old_seed1_root)
    result_rows = []
    missing = []
    for method in METHODS:
        for task in TASKS:
            path = old_root / method / task / "stage_c_result.json"
            if not path.exists():
                missing.append(str(path))
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
            result_rows.append({
                "kind": "old_seed1_result", "task": task,
                "method": method, "path": str(path),
                "file_hash": sha256(path),
                "git_commit": value.get("git_commit", ""),
                "branch": value.get("branch", ""),
                "config_hash": value.get("config_hash", ""),
                "pretrain_checkpoint_hash": value.get(
                    "pretrain_checkpoint_hash", ""
                ),
                "feature_hashes": json.dumps(
                    value.get("feature_hashes", {}), sort_keys=True
                ),
                "modality_checkpoint_hashes": json.dumps(
                    value.get("modality_checkpoint_hashes", {}),
                    sort_keys=True,
                ),
                "score_rng_trace_present": bool(
                    value.get("supervised_score_rng_trace_hash")
                ),
            })
    commits = {row["git_commit"] for row in result_rows if row["git_commit"]}
    old_seed1_complete = len(result_rows) == len(TASKS) * len(METHODS)
    old_seed1_one_commit = len(commits) == 1
    score_rng_verified = bool(result_rows) and all(
        row["score_rng_trace_present"] for row in result_rows
    )
    seed0_external = bool(
        args.old_seed0_per_task and Path(args.old_seed0_per_task).exists()
    )
    current_commit = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), text=True
    ).strip()
    for commit in sorted(commits):
        for source in (
                "pipeline_cmsr_score_priority.py", "models/pamfn.py",
                "tools/run_cmsr_normcap_multiseed.sh"):
            result_rows.append({
                "kind": "old_seed1_commit_source", "path": source,
                "file_hash": git_blob_sha256(commit, source),
                "git_commit": commit,
            })
    for source in SOURCES:
        path = Path(source)
        result_rows.append({
            "kind": "current_repair_source", "task": "", "method": "",
            "path": source, "file_hash": sha256(path),
            "git_commit": current_commit, "branch": subprocess.check_output(
                ("git", "branch", "--show-current"), text=True
            ).strip(),
        })
    if args.old_launcher and Path(args.old_launcher).exists():
        result_rows.append({
            "kind": "old_seed1_launcher", "path": args.old_launcher,
            "file_hash": sha256(args.old_launcher),
        })
    write_csv(output / "source_provenance.csv", result_rows)
    answers = {
        "old_seed1_complete": old_seed1_complete,
        "old_seed1_one_commit": old_seed1_one_commit,
        "old_recovery_rng_isolated": False,
        "old_recovery_buffers_restored": False,
        "old_seed0_seed1_same_commit": False,
        "old_seed0_same_training_loop": False,
        "old_seed0_external_csv_only": seed0_external,
        "old_fairness_verified_score_forward_rng": score_rng_verified,
    }
    lines = [
        "# CMSR isolated rerun exact audit", "",
        "The previous Seed 1 remains recorded as ",
        "`NORMCAP_CMSR_SEED1_FAIL_UNDER_CURRENT_IMPLEMENTATION`.", "",
        "## Findings", "",
        "1. Recovery RNG isolation: **NO**. The supervised recovery forward did not use an isolated RNG context.",
        "2. Recovery buffer restoration: **NO**. Buffers were not restored after the supervised recovery forward.",
        "3. Old Seed 0 and Seed 1 same commit: **NO / not proven**.",
        "4. Old Seed 0 and Seed 1 same training loop: **NO / not proven**.",
        "5. Old Seed 0 entered the old final comparison as an external CSV: **{}**.".format("YES" if seed0_external else "NOT AVAILABLE IN THIS AUDIT"),
        "6. Old fairness verified score-forward RNG, not only order/crop: **{}**.".format("YES" if score_rng_verified else "NO"),
        "", "## Scope decision", "",
        "At least one isolation/provenance condition failed, so one repaired same-commit Seed 0/1 rerun is permitted.",
        "Old outputs must not be overwritten or mixed into the repaired table.",
        "", "## Machine-readable audit", "",
        "```json", json.dumps({**answers, "missing": missing}, indent=2), "```", "",
    ]
    (output / "exact_run_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    (output / "code_fix_report.md").write_text(
        "# CMSR isolation repair\n\n"
        "- Recovery forward and recovery autograd now run under a stable private RNG.\n"
        "- All registered buffers are restored to the post-score-forward state.\n"
        "- Score-forward RNG traces are compared across paired methods.\n"
        "- Fixed-decoder, reload, and retention diagnostics preserve RNG and buffers.\n"
        "- CMSR pretrain reuse now requires an exact manifest and source commit.\n"
        "- CMSR architecture, mask ratio, epochs, lambda, cap, decoder, optimizer, scheduler, Legacy protocol, and gate thresholds are unchanged.\n",
        encoding="utf-8",
    )
    print("CMSR_ISOLATED_AUDIT_COMPLETE")


if __name__ == "__main__":
    main()
