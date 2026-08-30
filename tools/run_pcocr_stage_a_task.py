"""Run the four frozen PC-OCR Stage A methods for one task."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODES = (
    ("ordered", "none"),
    ("npair", "npair"),
    ("fixed", "fixed_ordinal_margin"),
    ("pcocr", "prototype_calibrated"),
)


def _run(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}); see {log_path}"
        )


def _parse_training_log(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"best avg coef:\s*([-+\d.e]+)\s+"
        r"best coef:\s*([-+\d.e]+)\s+"
        r"min avg loss:\s*([-+\d.e]+)\s+"
        r"min loss:\s*([-+\d.e]+)"
    )
    matches = pattern.findall(text)
    if not matches:
        raise RuntimeError(f"training summary missing: {path}")
    best_avg, best, min_avg, minimum = map(float, matches[-1])
    return {
        "best_avg_coef": best_avg * 100.0,
        "best_coef": best * 100.0,
        "min_avg_mse": min_avg,
        "min_mse": minimum,
    }


def _parse_test_log(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        r"Coef:\s*([-+\d.e]+)\s+Loss:\s*([-+\d.e]+)", text
    )
    if not matches:
        raise RuntimeError(f"checkpoint test summary missing: {path}")
    coefficient, mse = map(float, matches[-1])
    return {"checkpoint_coef": coefficient, "checkpoint_mse": mse}


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*arguments):
    completed = subprocess.run(
        ["git", *arguments], cwd=str(ROOT), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    return completed.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", required=True,
        choices=("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon"),
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--root", default="results/pcocr_stage_a_seed0"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--provenance", default="reports/pcocr/provenance.json"
    )
    args = parser.parse_args()
    provenance_path = Path(args.provenance)
    if not provenance_path.exists():
        raise FileNotFoundError(provenance_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    current_commit = _git_value("rev-parse", "HEAD")
    if provenance.get("experiment_commit") != current_commit:
        raise RuntimeError(
            "PCOCR_PROVENANCE_COMMIT_MISMATCH: "
            f"{provenance.get('experiment_commit')} != {current_commit}"
        )
    task_root = Path(args.root) / args.task
    task_root.mkdir(parents=True, exist_ok=True)

    common = [
        sys.executable, "-u", "main.py",
        "--gpu", args.gpu,
        "--feats", "2",
        "--action", args.task,
        "--multi_modality",
        "--seed", str(args.seed),
        "--ordinal_prototype_weight", "0.0001",
        "--ordinal_num_grades", "4",
        "--ordinal_prototype_dim", "128",
        "--ordinal_prototype_temperature", "0.1",
        "--ordinal_prototype_order_margin", "0.1",
        "--ordinal_prototype_order_scale", "0.1",
        "--quality_aux_mode", "ordered_prototype",
    ]
    results = []
    for method, mode in MODES:
        destination = task_root / method
        result_path = destination / "run_result.json"
        if args.resume and result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            results.append(result)
            print(f"SKIP_COMPLETE task={args.task} method={method}")
            continue
        destination.mkdir(parents=True, exist_ok=True)
        checkpoint = destination / "best_coef.pt"
        diagnostics = destination / "epoch_diagnostics.jsonl"
        audit = destination / "reproducibility_audit.json"
        train_log = destination / "train.log"
        test_log = destination / "checkpoint_test.log"
        test_metrics = destination / "same_checkpoint_metrics.json"
        mechanism = destination / "mechanism_metrics.json"
        for stale in (diagnostics, checkpoint, result_path):
            if stale.exists():
                stale.unlink()

        print(
            f"START task={args.task} method={method} gpu={args.gpu}",
            flush=True,
        )
        train_command = common + [
            "--ordinal_contrastive_mode", mode,
            "--save_final_model", str(checkpoint),
            "--diagnostics_jsonl", str(diagnostics),
            "--reproducibility_audit", str(audit),
        ]
        _run(train_command, train_log)
        if not checkpoint.exists():
            raise RuntimeError(f"best checkpoint missing: {checkpoint}")

        test_command = common + [
            "--ordinal_contrastive_mode", mode,
            "--test",
            "--ckpt_path", str(checkpoint),
            "--test_metrics_json", str(test_metrics),
        ]
        _run(test_command, test_log)
        checkpoint_metrics = json.loads(
            test_metrics.read_text(encoding="utf-8")
        )
        analysis_command = [
            sys.executable, "-u", "tools/analyze_pcocr_checkpoint.py",
            "--task", args.task,
            "--mode", mode,
            "--gpu", args.gpu,
            "--checkpoint", str(checkpoint),
            "--output", str(mechanism),
            "--seed", "20260828",
            "--max_pairs", "10000",
        ]
        _run(analysis_command, destination / "mechanism_analysis.log")
        result = {
            "task": args.task,
            "seed": args.seed,
            "method": method,
            "ordinal_contrastive_mode": mode,
            **_parse_training_log(train_log),
            "checkpoint_coef": checkpoint_metrics["coef"],
            "checkpoint_mse": checkpoint_metrics["mse"],
            "checkpoint_mae": checkpoint_metrics["mae"],
            "checkpoint_signed_bias": checkpoint_metrics[
                "signed_bias"
            ],
            "checkpoint_prediction_mean": checkpoint_metrics[
                "prediction_mean"
            ],
            "checkpoint_prediction_std": checkpoint_metrics[
                "prediction_std"
            ],
            "checkpoint_prediction_min": checkpoint_metrics[
                "prediction_min"
            ],
            "checkpoint_prediction_max": checkpoint_metrics[
                "prediction_max"
            ],
            "checkpoint_ground_truth_mean": checkpoint_metrics[
                "ground_truth_mean"
            ],
            "checkpoint_ground_truth_std": checkpoint_metrics[
                "ground_truth_std"
            ],
            "checkpoint_std_ratio": checkpoint_metrics["std_ratio"],
            "checkpoint_score_collapse": checkpoint_metrics[
                "score_collapse"
            ],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _file_hash(checkpoint),
            "diagnostics": str(diagnostics),
            "reproducibility_audit": str(audit),
            "mechanism_metrics": str(mechanism),
            "provenance": args.provenance,
            "git_commit": current_commit,
            "tracked_dirty": bool(
                _git_value("status", "--short", "--untracked-files=no")
            ),
            "command": train_command,
        }
        result_path.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        results.append(result)
        print(
            f"FINISH task={args.task} method={method} "
            f"best={result['best_coef']:.4f}",
            flush=True,
        )

    audits = [
        json.loads(Path(row["reproducibility_audit"]).read_text(
            encoding="utf-8"
        ))
        for row in results
    ]
    fairness = {
        "task": args.task,
        "initial_model_hash_equal": len({
            row["initial_model_sha256"] for row in audits
        }) == 1,
        "initial_pamfn_hash_equal": len({
            row["initial_pamfn_sha256"] for row in audits
        }) == 1,
        "quality_projector_hash_equal": len({
            row["quality_projector_sha256"] for row in audits
        }) == 1,
        "prototype_hash_equal": len({
            row["prototype_sha256"] for row in audits
        }) == 1,
        "axis_hash_equal": len({
            row["axis_sha256"] for row in audits
        }) == 1,
        "train_order_hash_equal": len({
            row["train_order_sha256"] for row in audits
        }) == 1,
        "crop_trace_hash_equal": len({
            row["crop_trace_sha256"] for row in audits
        }) == 1,
        "evaluation_rng_hash_equal": len({
            row["evaluation_rng_sha256"] for row in audits
        }) == 1,
        "fairness_config_hash_equal": len({
            row["fairness_config_sha256"] for row in audits
        }) == 1,
        "methods": [row["method"] for row in results],
    }
    fairness["passed"] = (
        fairness["initial_model_hash_equal"]
        and fairness["initial_pamfn_hash_equal"]
        and fairness["quality_projector_hash_equal"]
        and fairness["prototype_hash_equal"]
        and fairness["axis_hash_equal"]
        and fairness["train_order_hash_equal"]
        and fairness["crop_trace_hash_equal"]
        and fairness["evaluation_rng_hash_equal"]
        and fairness["fairness_config_hash_equal"]
    )
    (task_root / "fairness_gate.json").write_text(
        json.dumps(fairness, indent=2) + "\n", encoding="utf-8"
    )
    if not fairness["passed"]:
        raise RuntimeError(f"PCOCR_FAIRNESS_FAIL: {fairness}")
    print(f"TASK_FINISH task={args.task} fairness=PASS")


if __name__ == "__main__":
    main()
