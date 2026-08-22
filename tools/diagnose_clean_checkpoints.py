#!/usr/bin/env python
"""Post-hoc, test-only diagnosis of existing Clean-v1 checkpoints."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import build_model
from pipeline_clean import (
    TestAccessGuard,
    _json_ready_evaluation,
    build_clean_test_loader,
    evaluate,
    load_checkpoint,
)
from utils.reproducibility import stable_seed, state_dict_sha256


CHECKPOINTS = {
    "best_validation_srcc": "best_validation_srcc.pt",
    "best_validation_mse": "best_validation_mse.pt",
    "last": "last.pt",
}
DEFAULT_TASKS = ("PCS", "Ball", "Hoop")
DEFAULT_METHODS = ("base", "coral", "unordered", "ordered")


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def _load_payload(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _split_from_payload(payload):
    ids = payload["split_ids"]
    return {
        "task": payload["task"],
        "train_ids": ids["train_ids"],
        "validation_ids": ids["validation_ids"],
        "test_ids": ids["test_ids"],
        "thresholds": payload["thresholds"],
        "split_seed": payload["split_seed"],
    }


def _history_summary(path):
    if not path.exists():
        return {}
    records = [
        json.loads(line) for line in path.read_text(
            encoding="utf-8"
        ).splitlines() if line.strip()
    ]
    finite = [
        record for record in records
        if np.isfinite(record["validation"]["srcc"])
    ]
    if not finite:
        return {}
    best = max(finite, key=lambda value: value["validation"]["srcc"])
    guarded = [
        record for record in finite
        if not record["validation"].get("score_collapse", False)
    ]
    normal = max(
        guarded, key=lambda value: value["validation"]["srcc"]
    ) if guarded else None
    result = {
        "history_best_srcc_epoch": best["epoch"],
        "history_best_srcc": best["validation"]["srcc"],
        "history_best_srcc_mse": best["validation"]["mse"],
        "history_best_srcc_score_collapse": best["validation"].get(
            "score_collapse", False
        ),
    }
    if normal is not None:
        result.update({
            "history_best_noncollapse_epoch": normal["epoch"],
            "history_best_noncollapse_srcc": normal["validation"]["srcc"],
            "history_best_noncollapse_mse": normal["validation"]["mse"],
            "history_srcc_gap_to_noncollapse": (
                best["validation"]["srcc"]
                - normal["validation"]["srcc"]
            ),
        })
    return result


def _flatten(task, method, role, path, payload, evaluation, history):
    prototype = evaluation.get("prototype", {})
    validation = payload.get("history_record", {}).get("validation", {})
    return {
        "POST_HOC_DIAGNOSTIC_ONLY": True,
        "task": task,
        "method": method,
        "seed": payload.get("seed"),
        "checkpoint_role": role,
        "checkpoint": str(path),
        "availability": "available",
        "checkpoint_epoch": payload.get("epoch"),
        "validation_srcc": validation.get("srcc", ""),
        "validation_mse": validation.get("mse", ""),
        "validation_score_collapse": validation.get(
            "score_collapse", ""
        ),
        "srcc": evaluation["srcc"],
        "mse": evaluation["mse"],
        "mae": evaluation["mae"],
        "signed_bias": evaluation["signed_bias"],
        "prediction_mean": evaluation["prediction_mean"],
        "prediction_std": evaluation["prediction_std"],
        "prediction_min": evaluation["prediction_min"],
        "prediction_max": evaluation["prediction_max"],
        "ground_truth_mean": evaluation["ground_truth_mean"],
        "ground_truth_std": evaluation["ground_truth_std"],
        "std_ratio": evaluation["std_ratio"],
        "hard_prototype_occupancy": json.dumps(
            prototype.get("hard_grade_counts", [])
        ),
        "soft_expected_grade_std": prototype.get(
            "soft_expected_grade_std", ""
        ),
        "geometric_collapse": prototype.get(
            "geometric_collapse", False
        ),
        "occupancy_collapse": prototype.get(
            "hard_occupancy_collapse", False
        ),
        "soft_collapse": prototype.get("soft_collapse", False),
        "score_collapse": evaluation["score_collapse"],
        **history,
    }


def _evaluate_checkpoint(path, task, cache_path):
    payload = _load_payload(path)
    if payload.get("task") != task:
        raise ValueError(
            f"checkpoint task mismatch: {path}: {payload.get('task')}"
        )
    state_hash = state_dict_sha256(payload["state_dict"])
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("checkpoint_state_hash") == state_hash:
            return cached
    config = payload.get("config", {})
    model_config = config.get("model_config")
    dataset_config = config.get("dataset_config")
    if not model_config or not dataset_config:
        raise ValueError(f"checkpoint lacks full Clean config: {path}")
    model = build_model(**model_config)
    load_checkpoint(
        str(path), model, expected_task=task,
        expected_seed=int(payload["seed"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    guard = TestAccessGuard()
    guard.mark_training_complete()
    loader = build_clean_test_loader(
        dataset_config, _split_from_payload(payload), guard=guard
    )
    evaluation = evaluate(
        model, loader, include_coral=True,
        eval_seed=stable_seed(
            task, payload["seed"], payload["split_seed"], "test"
        ),
    )
    value = {
        "POST_HOC_DIAGNOSTIC_ONLY": True,
        "checkpoint_state_hash": state_hash,
        "payload": {
            "task": payload["task"],
            "seed": payload["seed"],
            "split_seed": payload["split_seed"],
            "epoch": payload["epoch"],
            "history_record": payload.get("history_record", {}),
        },
        "evaluation": _json_ready_evaluation(evaluation),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return value


def _diagnosis(rows):
    available = [r for r in rows if r["availability"] == "available"]
    grouped = {}
    for row in available:
        grouped.setdefault((row["task"], row["method"]), {})[
            row["checkpoint_role"]
        ] = row
    pcs = grouped.get(("PCS", "ordered"), {})
    pcs_srcc = pcs.get("best_validation_srcc")
    pcs_alternatives = [
        pcs.get("best_validation_mse"), pcs.get("last")
    ]
    pcs_alternatives = [
        row for row in pcs_alternatives
        if row is not None and not row["score_collapse"]
    ]
    selection_explains_pcs = bool(
        pcs_srcc is not None and pcs_srcc["score_collapse"]
        and pcs_alternatives
    )
    cross_method = []
    for (task, method), roles in sorted(grouped.items()):
        selected = roles.get("best_validation_srcc")
        alternatives = [
            roles.get("best_validation_mse"), roles.get("last")
        ]
        if (
                selected is not None and selected["score_collapse"]
                and any(
                    row is not None and not row["score_collapse"]
                    for row in alternatives
                )):
            cross_method.append(f"{task}/{method}")
    lines = [
        "# Checkpoint selection diagnosis",
        "",
        "所有 test 结果均为 **POST_HOC_DIAGNOSTIC_ONLY**，不能作为论文主结果。",
        "",
        "## PCS / Ordered",
        "",
    ]
    if pcs_srcc is None:
        lines.append("缺少 PCS/Ordered best-validation-SRCC checkpoint，无法判定。")
    else:
        lines.append(
            "best-SRCC checkpoint：epoch {}，test SRCC {:.4f}，MSE "
            "{:.6f}，score collapse={}。".format(
                pcs_srcc["checkpoint_epoch"], pcs_srcc["srcc"],
                pcs_srcc["mse"], pcs_srcc["score_collapse"]
            )
        )
        for row in pcs_alternatives:
            lines.append(
                "- {}：epoch {}，test SRCC {:.4f}，MSE {:.6f}，"
                "score collapse=False。".format(
                    row["checkpoint_role"], row["checkpoint_epoch"],
                    row["srcc"], row["mse"]
                )
            )
        lines.append("")
        lines.append(
            "判定：{}。".format(
                "存在正常尺度的真实 checkpoint，collapse 主要受 "
                "SRCC-only selection 影响"
                if selection_explains_pcs else
                "现有真实 checkpoint 尚不能证明 collapse 主要来自选择规则"
            )
        )
    lines.extend([
        "", "## 跨方法检查", "",
        "出现‘best-SRCC collapse、但存在非 collapse checkpoint’的组合："
        + ("、".join(cross_method) if cross_method else "无"),
        "",
        "完整数值见 `posthoc_checkpoint_diagnostic.csv`。",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_v1_root", required=True)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument(
        "--output_csv", default="reports/posthoc_checkpoint_diagnostic.csv"
    )
    parser.add_argument(
        "--report", default="reports/checkpoint_selection_diagnosis.md"
    )
    parser.add_argument(
        "--cache_dir", default="reports/posthoc_checkpoint_details"
    )
    args = parser.parse_args()
    root = Path(args.clean_v1_root)
    cache_root = Path(args.cache_dir)
    rows = []
    for task in args.tasks:
        for method in args.methods:
            directory = root / task / method
            history = _history_summary(
                directory / "validation_history.jsonl"
            )
            for role, filename in CHECKPOINTS.items():
                path = directory / filename
                if not path.exists():
                    rows.append({
                        "POST_HOC_DIAGNOSTIC_ONLY": True,
                        "task": task, "method": method, "seed": 0,
                        "checkpoint_role": role,
                        "checkpoint": str(path),
                        "availability": "checkpoint_unavailable",
                        **history,
                    })
                    continue
                cached = _evaluate_checkpoint(
                    path, task,
                    cache_root / task / method / f"{role}.json",
                )
                payload = cached["payload"]
                payload["history_record"] = payload.get(
                    "history_record", {}
                )
                rows.append(_flatten(
                    task, method, role, path, payload,
                    cached["evaluation"], history,
                ))
    _write_csv(Path(args.output_csv), rows)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(_diagnosis(rows), encoding="utf-8")
    print(f"wrote {args.output_csv} ({len(rows)} rows)")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
