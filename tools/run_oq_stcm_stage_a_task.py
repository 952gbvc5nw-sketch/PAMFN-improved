#!/usr/bin/env python
"""Run one OQ-STCM Stage-A task through all paired methods."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


METHODS = (
    "base",
    "dense",
    "sparse",
    "ordered",
    "ordered_sparse_unguided",
    "oq_stcm",
)
ACTION_EPOCHS = {
    "TES": 100,
    "PCS": 100,
    "Ball": 500,
    "Clubs": 100,
    "Hoop": 300,
    "Ribbon": 20,
}
SOURCE_FILES = (
    "datasets.py",
    "main.py",
    "pipeline.py",
    "configs/FISV_feats2.py",
    "configs/RG_feats2.py",
    "models/pamfn.py",
    "models/temporal_cue.py",
)
ORDERED_ARGS = (
    "--ordinal_prototype_weight", "0.0001",
    "--ordinal_prototype_dim", "128",
    "--ordinal_num_grades", "4",
    "--ordinal_prototype_temperature", "0.1",
    "--ordinal_prototype_order_margin", "0.1",
    "--ordinal_prototype_order_scale", "0.1",
)
SUMMARY_PATTERN = re.compile(
    r"best avg coef:\s*(?P<best_avg_coef>[-+.\deE]+)\s+"
    r"best coef:\s*(?P<best_coef>[-+.\deE]+)\s+"
    r"min avg loss:\s*(?P<min_avg_loss>[-+.\deE]+)\s+"
    r"min loss:\s*(?P<min_loss>[-+.\deE]+)"
)
EVAL_PATTERN = re.compile(
    r"Coef:\s*(?P<coef>[-+.\deE]+)\s+"
    r"Loss:\s*(?P<mse>[-+.\deE]+)"
)
EPOCH_PATTERN = re.compile(
    r"Epoch\[(?P<epoch>\d+)/(?P<epochs>\d+)\].*?"
    r"Loss\s+[-+.\deE]+/(?P<mse_x100>[-+.\deE]+).*?"
    r"Coef\s+[-+.\deE]+/(?P<coef>[-+.\deE]+).*?"
    r"TestStd\s+(?P<prediction_std>[-+.\deE]+)"
)
CUE_PATTERN = re.compile(
    r"CueSupport\s+(?P<high>[-+.\deE]+)/(?P<low>[-+.\deE]+)\s+"
    r"Overlap\s+(?P<overlap>[-+.\deE]+)\s+"
    r"Residual\s+(?P<residual>[-+.\deE]+)\s+"
    r"QSep\s+(?P<q_separation>[-+.\deE]+)\s+"
    r"Guide\s+(?P<guidance>[-+.\deE]+)"
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_smoke_gate(path):
    gate = read_json(path)
    if not gate.get("passed") or gate.get("decision") != (
            "OQ_STCM_CUE_SMOKE_PASS"):
        raise RuntimeError(f"OQ_STCM_SMOKE_GATE_FAILED: {path}")
    return gate


def method_args(method):
    if method == "base":
        return []
    if method == "dense":
        return ["--temporal_cue_mode", "dense"]
    if method == "sparse":
        return ["--temporal_cue_mode", "sparse"]
    if method == "ordered":
        return list(ORDERED_ARGS)
    if method == "ordered_sparse_unguided":
        return list(ORDERED_ARGS) + [
            "--temporal_cue_mode", "ordered_sparse_unguided",
        ]
    if method == "oq_stcm":
        return list(ORDERED_ARGS) + [
            "--temporal_cue_mode", "ordered_quality_sparse",
        ]
    raise ValueError(f"unsupported method: {method}")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint(repo):
    digest = hashlib.sha256()
    for relative in SOURCE_FILES:
        path = Path(repo) / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def run_and_log(command, path, cwd):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            handle.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(
            f"command failed with exit code {return_code}: "
            + " ".join(command)
        )


def git_commit(repo):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), text=True
    ).strip()


def parse_training_log(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    summaries = list(SUMMARY_PATTERN.finditer(text))
    if not summaries:
        raise RuntimeError(f"training summary missing: {path}")
    summary = {
        key: float(value)
        for key, value in summaries[-1].groupdict().items()
    }
    summary["best_coef"] *= 100.0
    summary["best_avg_coef"] *= 100.0

    epoch_rows = []
    for line in text.splitlines():
        match = EPOCH_PATTERN.search(line)
        if not match:
            continue
        row = {
            key: float(value)
            for key, value in match.groupdict().items()
        }
        row["epoch"] = int(row["epoch"])
        row["epochs"] = int(row["epochs"])
        cue = CUE_PATTERN.search(line)
        if cue:
            row.update({
                f"cue_{key}": float(value)
                for key, value in cue.groupdict().items()
            })
        epoch_rows.append(row)
    finite_rows = [
        row for row in epoch_rows if math.isfinite(row["coef"])
    ]
    if not finite_rows:
        raise RuntimeError(f"no finite epoch metrics: {path}")
    best_epoch = max(finite_rows, key=lambda row: row["coef"])
    summary.update({
        "best_epoch": best_epoch["epoch"],
        "best_epoch_test_mse": best_epoch["mse_x100"] / 100.0,
        "best_epoch_prediction_std": best_epoch["prediction_std"],
        "nan_coef_epochs": len(epoch_rows) - len(finite_rows),
        "epoch_count": len(epoch_rows),
        "best_epoch_cue": {
            key: value for key, value in best_epoch.items()
            if key.startswith("cue_")
        },
        "last_epoch_cue": {
            key: value for key, value in epoch_rows[-1].items()
            if key.startswith("cue_")
        },
    })
    return summary


def parse_evaluation_log(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    matches = list(EVAL_PATTERN.finditer(text))
    if not matches:
        raise RuntimeError(f"checkpoint evaluation missing: {path}")
    values = matches[-1].groupdict()
    return {
        "checkpoint_coef": float(values["coef"]) * 100.0,
        "checkpoint_mse": float(values["mse"]),
    }


def valid_completed_result(path, action, seed, method, fingerprint):
    if not Path(path).is_file():
        return False
    try:
        result = read_json(path)
    except (OSError, ValueError):
        return False
    return (
        result.get("status") == "complete"
        and result.get("action") == action
        and result.get("seed") == seed
        and result.get("method") == method
        and result.get("source_fingerprint") == fingerprint
        and Path(result.get("checkpoint", "")).is_file()
    )


def archive_incomplete(directory):
    directory = Path(directory)
    if not directory.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = directory.with_name(
        directory.name + f".incomplete_{stamp}"
    )
    suffix = 1
    while destination.exists():
        destination = directory.with_name(
            directory.name + f".incomplete_{stamp}_{suffix}"
        )
        suffix += 1
    directory.rename(destination)


def finalize_result(
        args, run_dir, checkpoint, train_log, eval_log,
        training_commit, finalizer_commit, fingerprint, started):
    metrics = parse_training_log(train_log)
    metrics.update(parse_evaluation_log(eval_log))
    coefficient_error = abs(
        metrics["checkpoint_coef"] - metrics["best_coef"]
    )
    result = {
        "status": "complete",
        "action": args.action,
        "seed": args.seed,
        "method": run_dir.name,
        "gpu": str(args.gpu),
        "git_commit": training_commit,
        "training_git_commit": training_commit,
        "finalizer_git_commit": finalizer_commit,
        "source_fingerprint": fingerprint,
        "started_at": started,
        "finished_at": utc_now(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "formal_metric_source": "online_legacy_best_epoch",
        "formal_mse_at_best_coef": metrics["best_epoch_test_mse"],
        "checkpoint_retest_diagnostic_only": True,
        "checkpoint_retest_matches_online": coefficient_error <= 0.02,
        "checkpoint_coef_error_pp": coefficient_error,
        **metrics,
    }
    atomic_json(run_dir / "run_result.json", result)
    return result


def recover_completed_training(
        args, repo, run_dir, common, specific,
        finalizer_commit, fingerprint):
    manifest_path = run_dir / "run_manifest.json"
    checkpoint = run_dir / "best_coef.pt"
    train_log = run_dir / "train.log"
    eval_log = run_dir / "checkpoint_eval.log"
    required = (manifest_path, checkpoint, train_log)
    if not all(path.is_file() for path in required):
        return None
    try:
        manifest = read_json(manifest_path)
        metrics = parse_training_log(train_log)
    except (OSError, ValueError, RuntimeError):
        return None
    identity = (
        manifest.get("action"), manifest.get("seed"),
        manifest.get("method"),
    )
    if identity != (args.action, args.seed, run_dir.name):
        return None
    train_command = manifest.get("train_command", [])
    if not train_command:
        return None
    recorded_python = Path(train_command[0]).resolve()
    current_python = Path(sys.executable).resolve()
    if recorded_python != current_python:
        print(
            "RECOVERY_SKIPPED_PYTHON_MISMATCH: "
            f"recorded={recorded_python} current={current_python}",
            flush=True,
        )
        return None
    if metrics["epoch_count"] != ACTION_EPOCHS[args.action]:
        return None
    if not eval_log.is_file():
        evaluation_command = common + specific + [
            "--test", "--ckpt_path", str(checkpoint),
        ]
        run_and_log(evaluation_command, eval_log, repo)
    return finalize_result(
        args=args,
        run_dir=run_dir,
        checkpoint=checkpoint,
        train_log=train_log,
        eval_log=eval_log,
        training_commit=manifest.get("git_commit", finalizer_commit),
        finalizer_commit=finalizer_commit,
        fingerprint=fingerprint,
        started=manifest.get("started_at", utc_now()),
    )


def run_method(args, repo, commit, fingerprint, method):
    run_dir = Path(args.output_root).resolve() / args.action / method
    result_path = run_dir / "run_result.json"
    if args.resume and valid_completed_result(
            result_path, args.action, args.seed, method, fingerprint):
        print(
            f"SKIP complete: action={args.action} method={method}",
            flush=True,
        )
        return
    common = [
        sys.executable,
        "-u",
        "main.py",
        "--gpu", str(args.gpu),
        "--feats", "2",
        "--action", args.action,
        "--multi_modality",
        "--seed", str(args.seed),
        "--sequence_sampling", "legacy",
    ]
    specific = method_args(method)
    if args.resume and run_dir.is_dir():
        recovered = recover_completed_training(
            args=args,
            repo=repo,
            run_dir=run_dir,
            common=common,
            specific=specific,
            finalizer_commit=commit,
            fingerprint=fingerprint,
        )
        if recovered is not None:
            print(
                f"RECOVER complete training: action={args.action} "
                f"method={method} best={recovered['best_coef']:.2f} "
                f"retest_delta={recovered['checkpoint_coef_error_pp']:.2f}pp",
                flush=True,
            )
            return
    archive_incomplete(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = run_dir / "best_coef.pt"
    train_log = run_dir / "train.log"
    eval_log = run_dir / "checkpoint_eval.log"
    train_command = common + specific + [
        "--save_final_model", str(checkpoint),
    ]
    started = utc_now()
    atomic_json(run_dir / "run_manifest.json", {
        "action": args.action,
        "seed": args.seed,
        "method": method,
        "gpu": str(args.gpu),
        "git_commit": commit,
        "source_fingerprint": fingerprint,
        "started_at": started,
        "train_command": train_command,
        "evaluation_protocol": "legacy",
    })
    print(
        f"START action={args.action} method={method} gpu={args.gpu}",
        flush=True,
    )
    run_and_log(train_command, train_log, repo)
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError(f"best checkpoint missing: {checkpoint}")
    evaluation_command = common + specific + [
        "--test", "--ckpt_path", str(checkpoint),
    ]
    run_and_log(evaluation_command, eval_log, repo)
    result = finalize_result(
        args=args,
        run_dir=run_dir,
        checkpoint=checkpoint,
        train_log=train_log,
        eval_log=eval_log,
        training_commit=commit,
        finalizer_commit=commit,
        fingerprint=fingerprint,
        started=started,
    )
    print(
        f"FINISH action={args.action} method={method} "
        f"best={result['best_coef']:.2f} "
        f"retest_delta={result['checkpoint_coef_error_pp']:.2f}pp",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action",
        required=True,
        choices=("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon"),
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_root", required=True)
    parser.add_argument(
        "--smoke_gate",
        default="reports/oq_stcm_v2_cue_smoke/cue_smoke_gate.json",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    os.environ["PYTHONPATH"] = str(repo) + os.pathsep + os.environ.get(
        "PYTHONPATH", ""
    )
    require_smoke_gate(repo / args.smoke_gate)
    commit = git_commit(repo)
    fingerprint = source_fingerprint(repo)
    for method in METHODS:
        run_method(args, repo, commit, fingerprint, method)
    print(f"TASK_COMPLETE action={args.action}", flush=True)


if __name__ == "__main__":
    main()
