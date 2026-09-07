#!/usr/bin/env python3
"""Run one four-cell Ordered x CMSR factorial experiment."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = {
    "base": ("score_only", "none"),
    "ordered": ("score_only", "ordered_prototype"),
    "cmsr": ("norm_cap", "none"),
    "ordered_cmsr": ("norm_cap", "ordered_prototype"),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_checkpoint(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def validate_pretrain(path, task, seed, allow_smoke=False):
    payload = load_checkpoint(path)
    expected_epochs = (1, 50) if allow_smoke else (50,)
    checks = {
        "mode": payload.get("mode") == "cmsr",
        "task": payload.get("task") == task,
        "seed": int(payload.get("seed", -1)) == seed,
        "pretrain_epochs": int(
            payload.get("pretrain_epochs", -1)
        ) in expected_epochs,
        "test_access_count": int(payload.get("test_access_count", -1)) == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "ORDERED_CMSR_PRETRAIN_MISMATCH: " + ",".join(failed)
        )
    return payload


def run_logged(command, log_path):
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
        )
    if completed.returncode:
        raise RuntimeError(
            "ORDERED_CMSR_COMMAND_FAILED: {} (see {})".format(
                " ".join(command), path
            )
        )


def common_command(args, quality_mode):
    return [
        sys.executable,
        "-u",
        "main.py",
        "--gpu",
        str(args.gpu),
        "--feats",
        "2",
        "--action",
        args.action,
        "--multi_modality",
        "--seed",
        str(args.seed),
        "--eval_protocol",
        "legacy",
        "--quality_aux_mode",
        quality_mode,
        "--scorer_mode",
        "original",
    ]


def obtain_pretrain(args, task_root):
    if args.pretrain_checkpoint:
        candidate = Path(args.pretrain_checkpoint)
        validate_pretrain(candidate, args.action, args.seed, args.smoke)
        return candidate, "provided"
    destination = task_root / "pretrain"
    checkpoint = destination / "cmsr_pretrain_final.pt"
    if checkpoint.is_file():
        validate_pretrain(checkpoint, args.action, args.seed, args.smoke)
        return checkpoint, "local_resume"
    print(
        "START pretrain task={} seed={} gpu={}".format(
            args.action, args.seed, args.gpu
        ),
        flush=True,
    )
    command = common_command(args, "none") + [
        "--representation_pretrain",
        "cmsr",
        "--cmsr_pretrain_epochs",
        "1" if args.smoke else "50",
        "--cmsr_output_dir",
        str(destination),
    ]
    run_logged(command, destination / "train.log")
    validate_pretrain(checkpoint, args.action, args.seed, args.smoke)
    return checkpoint, "newly_trained"


def validate_result(path, task, seed, method, smoke=False):
    payload = load_json(path)
    stage_mode, quality_mode = METHODS[method]
    expected_ordered = quality_mode == "ordered_prototype"
    checks = {
        "task": payload.get("task") == task,
        "seed": int(payload.get("seed", -1)) == seed,
        "protocol": payload.get("evaluation_protocol") == "legacy",
        "mode": payload.get("mode") == stage_mode,
        "factorial_method": payload.get("factorial_method") == method,
        "factorial": bool(payload.get("factorial")),
        "ordered": bool(
            payload.get("quality_signature", {}).get("ordered")
        ) == expected_ordered,
        "recovery": bool(payload.get("recovery_active")) == (
            stage_mode == "norm_cap"
        ),
        "reload": float(
            payload.get("checkpoint_reload_max_metric_difference", 1.0)
        ) <= 1e-6,
    }
    if not smoke:
        checks["full_run"] = int(
            payload.get("smoke_optimizer_steps", -1)
        ) == 0
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "ORDERED_CMSR_RESULT_MISMATCH: {}/{} {}".format(
                task, method, ",".join(failed)
            )
        )
    return payload


def run_method(args, task_root, pretrain, method):
    mode, quality_mode = METHODS[method]
    destination = task_root / method
    result_path = destination / "stage_c_result.json"
    if args.resume and result_path.is_file():
        result = validate_result(
            result_path, args.action, args.seed, method, args.smoke
        )
        print(
            "SKIP complete task={} seed={} method={}".format(
                args.action, args.seed, method
            ),
            flush=True,
        )
        return result
    print(
        "START task={} seed={} method={} gpu={}".format(
            args.action, args.seed, method, args.gpu
        ),
        flush=True,
    )
    command = common_command(args, quality_mode) + [
        "--epochs",
        "1" if args.smoke else str(args.epochs),
        "--representation_pretrain",
        "none",
        "--cmsr_score_priority_operation",
        "stage_c",
        "--ordered_cmsr_factorial",
        "--cmsr_score_priority_mode",
        mode,
        "--cmsr_score_priority_output_dir",
        str(destination),
        "--cmsr_pretrain_checkpoint",
        str(pretrain),
        "--cmsr_transfer_audit_ids",
        args.audit_ids,
    ]
    if args.smoke:
        command.extend(["--cmsr_score_priority_steps", "2"])
    if args.resume and (destination / "last_resume.pt").is_file():
        command.append("--cmsr_score_priority_resume")
    run_logged(command, destination / "train.log")
    return validate_result(
        result_path, args.action, args.seed, method, args.smoke
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=TASKS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--audit_ids", required=True)
    parser.add_argument("--pretrain_checkpoint", default="")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    task_root = Path(args.root) / "seed{}".format(args.seed) / args.action
    task_root.mkdir(parents=True, exist_ok=True)
    audit = load_json(args.audit_ids)
    if audit.get("task") != args.action or len(audit.get("sample_ids", [])) != 32:
        raise RuntimeError("ORDERED_CMSR_AUDIT_IDS_MISMATCH")
    pretrain, pretrain_source = obtain_pretrain(args, task_root)
    results = {
        method: run_method(args, task_root, pretrain, method)
        for method in METHODS
    }
    common_hashes = {
        value["common_initial_pamfn_hash"] for value in results.values()
    }
    data_hashes = {
        value["supervised_data_trace_hash"] for value in results.values()
    }
    if len(common_hashes) != 1:
        raise RuntimeError("ORDERED_CMSR_COMMON_INITIAL_STATE_MISMATCH")
    if len(data_hashes) != 1:
        raise RuntimeError("ORDERED_CMSR_DATA_TRACE_MISMATCH")

    coefficients = {
        method: float(value["best_coef"])
        for method, value in results.items()
    }
    interaction = (
        coefficients["ordered_cmsr"]
        - coefficients["ordered"]
        - coefficients["cmsr"]
        + coefficients["base"]
    )
    payload = {
        "task": args.action,
        "seed": int(args.seed),
        "gpu": int(args.gpu),
        "pretrain_checkpoint": str(pretrain),
        "pretrain_source": pretrain_source,
        "methods": coefficients,
        "ordered_delta": coefficients["ordered"] - coefficients["base"],
        "cmsr_delta": coefficients["cmsr"] - coefficients["base"],
        "combined_delta": (
            coefficients["ordered_cmsr"] - coefficients["base"]
        ),
        "combined_vs_best_single": (
            coefficients["ordered_cmsr"]
            - max(coefficients["ordered"], coefficients["cmsr"])
        ),
        "factorial_interaction": interaction,
        "common_initial_pamfn_hash": next(iter(common_hashes)),
        "supervised_data_trace_hash": next(iter(data_hashes)),
    }
    (task_root / "factorial_result.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "TASK_FINISH task={} seed={} combined={:+.2f} "
        "vs_best_single={:+.2f} interaction={:+.2f}".format(
            args.action,
            args.seed,
            payload["combined_delta"],
            payload["combined_vs_best_single"],
            interaction,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
