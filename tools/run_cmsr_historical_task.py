#!/usr/bin/env python3
"""Run one paired Base / historical dynamic Norm-Cap task."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_checkpoint(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch 1.8 used by the PAMFN server.
        return torch.load(str(path), map_location="cpu")


def validate_pretrain(path, task, seed, allow_smoke=False):
    payload = load_checkpoint(path)
    expected_epochs = (1, 50) if allow_smoke else (50,)
    checks = {
        "mode": payload.get("mode") == "cmsr",
        "task": payload.get("task") == task,
        "seed": int(payload.get("seed", -1)) == seed,
        "pretrain_epochs": int(payload.get("pretrain_epochs", -1)) in expected_epochs,
        "test_access_count": int(payload.get("test_access_count", -1)) == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "CMSR_HISTORICAL_PRETRAIN_MISMATCH: " + ",".join(failed)
        )
    return payload


def validate_result(path, task, seed, mode, smoke=False):
    payload = load_json(path)
    checks = {
        "task": payload.get("task") == task,
        "seed": int(payload.get("seed", -1)) == seed,
        "protocol": payload.get("evaluation_protocol") == "legacy",
    }
    if mode == "base":
        checks["mode"] = payload.get("mode") == "none"
    else:
        checks.update({
            "mode": payload.get("mode") == "norm_cap",
            "lambda_rec": abs(float(payload.get("lambda_rec", -1)) - 0.1) < 1e-12,
            "gradient_cap": abs(
                float(payload.get("recovery_gradient_cap", -1)) - 0.5
            ) < 1e-12,
        })
        if not smoke:
            checks["full_run"] = int(payload.get("smoke_optimizer_steps", -1)) == 0
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "CMSR_HISTORICAL_RESULT_MISMATCH: {}/{} {}".format(
                task, mode, ",".join(failed)
            )
        )
    return payload


def run_logged(command, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
        )
    if completed.returncode:
        raise RuntimeError(
            "CMSR_HISTORICAL_COMMAND_FAILED: {} (see {})".format(
                " ".join(command), log_path
            )
        )


def common_command(args):
    return [
        sys.executable, "-u", "main.py",
        "--gpu", str(args.gpu), "--feats", "2",
        "--action", args.action, "--multi_modality",
        "--seed", str(args.seed), "--eval_protocol", "legacy",
        "--quality_aux_mode", "none", "--scorer_mode", "original",
    ]


def find_pretrain(args, task_root):
    if args.seed == 0 and args.historical_seed0_pretrain_root:
        candidate = (
            Path(args.historical_seed0_pretrain_root) / args.action
            / "cmsr_pretrain" / "cmsr_pretrain_final.pt"
        )
        if candidate.is_file():
            validate_pretrain(candidate, args.action, args.seed)
            return candidate, "historical_seed0_reuse"
    destination = task_root / "pretrain"
    checkpoint = destination / "cmsr_pretrain_final.pt"
    if checkpoint.is_file():
        validate_pretrain(checkpoint, args.action, args.seed)
        return checkpoint, "local_resume"
    print("START pretrain task={} seed={} gpu={}".format(
        args.action, args.seed, args.gpu
    ), flush=True)
    command = common_command(args) + [
        "--representation_pretrain", "cmsr",
        "--cmsr_pretrain_epochs", "50",
        "--cmsr_output_dir", str(destination),
    ]
    run_logged(command, destination / "train.log")
    validate_pretrain(checkpoint, args.action, args.seed)
    return checkpoint, "newly_trained"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=TASKS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--audit_ids", required=True)
    parser.add_argument("--historical_seed0_pretrain_root", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    task_root = Path(args.root) / "seed{}".format(args.seed) / args.action
    task_root.mkdir(parents=True, exist_ok=True)
    audit = load_json(args.audit_ids)
    if audit.get("task") != args.action or len(audit.get("sample_ids", [])) != 32:
        raise RuntimeError("CMSR_HISTORICAL_AUDIT_IDS_MISMATCH")
    pretrain, pretrain_source = find_pretrain(args, task_root)

    base_dir = task_root / "base"
    base_result = base_dir / "stage_a_result.json"
    if args.resume and base_result.is_file():
        print("SKIP base task={} seed={}".format(args.action, args.seed), flush=True)
    else:
        print("START base task={} seed={} gpu={}".format(
            args.action, args.seed, args.gpu
        ), flush=True)
        run_logged(common_command(args) + [
            "--representation_pretrain", "none", "--cmsr_stage_a",
            "--cmsr_output_dir", str(base_dir),
        ], base_dir / "train.log")
    base = validate_result(base_result, args.action, args.seed, "base")

    norm_dir = task_root / "norm_cap"
    norm_result = norm_dir / "stage_c_result.json"
    if args.resume and norm_result.is_file():
        print("SKIP norm_cap task={} seed={}".format(
            args.action, args.seed
        ), flush=True)
    else:
        print("START norm_cap task={} seed={} gpu={}".format(
            args.action, args.seed, args.gpu
        ), flush=True)
        command = common_command(args) + [
            "--representation_pretrain", "none",
            "--cmsr_score_priority_operation", "stage_c",
            "--cmsr_score_priority_mode", "norm_cap",
            "--cmsr_score_priority_output_dir", str(norm_dir),
            "--cmsr_pretrain_checkpoint", str(pretrain),
            "--cmsr_transfer_audit_ids", args.audit_ids,
        ]
        if args.resume and (norm_dir / "last_resume.pt").is_file():
            command.append("--cmsr_score_priority_resume")
        run_logged(command, norm_dir / "train.log")
    norm = validate_result(norm_result, args.action, args.seed, "norm_cap")

    paired = {
        "task": args.action,
        "seed": args.seed,
        "gpu": args.gpu,
        "pretrain_checkpoint": str(pretrain),
        "pretrain_source": pretrain_source,
        "base_best_coef": float(base["best_coef"]),
        "norm_cap_best_coef": float(norm["best_coef"]),
        "best_coef_delta": float(norm["best_coef"] - base["best_coef"]),
        "base_best_avg_coef": float(base["best_avg_coef"]),
        "norm_cap_best_avg_coef": float(norm["best_avg_coef"]),
        "best_avg_delta": float(
            norm["best_avg_coef"] - base["best_avg_coef"]
        ),
    }
    (task_root / "paired_result.json").write_text(
        json.dumps(paired, indent=2) + "\n", encoding="utf-8"
    )
    print("TASK_FINISH task={} seed={} delta={:+.4f}".format(
        args.action, args.seed, paired["best_coef_delta"]
    ), flush=True)


if __name__ == "__main__":
    main()
