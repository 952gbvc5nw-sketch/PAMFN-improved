#!/usr/bin/env python
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr

from datasets import get_train_quality_thresholds, read_labels
from pipeline import (
    _load_state_dict, _prepare_batch, build_dataset, build_model,
    setup_seed,
)


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def fisher_mean(values):
    values = np.clip(np.asarray(values, dtype=np.float64), -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(values))))


def occupancy_collapsed(counts, threshold=0.90):
    return max(counts) / max(sum(counts), 1) > threshold


def _stats(values, prefix):
    values = np.asarray(values, dtype=np.float64)
    result = {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
    }
    for name, q in (("q00", 0), ("q25", .25), ("q50", .5), ("q75", .75), ("q100", 1)):
        result[f"{prefix}_{name}"] = float(np.quantile(values, q))
    return result


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _configs(task, thresholds):
    if task in ("TES", "PCS"):
        import configs.FISV_feats2 as config
    else:
        import configs.RG_feats2 as config
    current = config.multi_modality
    dataset = dict(
        dataset_name=task, feat_dir="./data/features",
        rgb_feat=config.features["V"], flow_feat=config.features["F"],
        audio_feat=config.features["A"], batch_size=current["batch_size"],
        num_workers=current["num_workers"],
    )
    model = {"model_name": "pamfn_final", "model_conf": dict(
        model_dim=current["model_dim"], fc_drop=current["fc_drop"],
        fc_r=current["fc_r"], feat_drop=current["feat_drop"], K=current["K"],
        ms_heads=current["ms_heads"], cm_heads=current["cm_heads"],
        ckpt_dir=current["ckpt_dir"], rgb_ckpt_name=current["rgb_ckpt_name"],
        flow_ckpt_name=current["flow_ckpt_name"],
        audio_ckpt_name=current["audio_ckpt_name"], dataset_name=task,
        ordinal_prototype_weight=1e-4, ordinal_quality_thresholds=thresholds,
        ordinal_num_grades=4, ordinal_prototype_dim=128,
        ordinal_prototype_temperature=.1,
        ordinal_prototype_order_margin=.1,
        ordinal_prototype_order_scale=.1,
    )}
    return dataset, model


def _validate_log(path, task, seed):
    if not path.exists():
        return False, "result log missing"
    text = path.read_text(encoding="utf-8", errors="replace")
    expected = f"Run: action={task} feats=2 seed={seed}"
    return expected in text, ("ok" if expected in text else "task/seed header mismatch")


def _evaluate(entry, root, normalization):
    task, seed = entry["task"], int(entry["seed"])
    setup_seed(seed)
    expected_config = (
        "configs/FISV_feats2.py"
        if task in ("TES", "PCS") else "configs/RG_feats2.py"
    )
    if entry.get("config") != expected_config:
        raise ValueError(
            f"{task}/seed{seed}: action config mismatch; "
            f"expected {expected_config}, got {entry.get('config')}"
        )
    expected_divisor = 45 if task in ("TES", "PCS") else 25
    expected_column = (
        1 if task == "TES" else 2 if task == "PCS" else 3
    )
    declared_normalization = normalization.get(task, {})
    if (
            declared_normalization.get("divisor") != expected_divisor
            or declared_normalization.get("raw_column") != expected_column):
        raise ValueError(
            f"{task}/seed{seed}: manifest normalization mismatch"
        )
    checkpoint = root / entry["checkpoint"]
    log_path = root / entry["result_log"]
    if not checkpoint.exists():
        raise FileNotFoundError(str(checkpoint))
    state = _load_state_dict(str(checkpoint))
    required = ("quality_prototypes", "quality_axis", "ordinal_thresholds")
    missing = [name for name in required if name not in state]
    if missing:
        raise ValueError(f"{task}/seed{seed}: missing {missing}")
    prototypes_raw = state["quality_prototypes"].float()
    if tuple(prototypes_raw.shape) != (4, 128):
        raise ValueError(f"{task}/seed{seed}: prototype shape {tuple(prototypes_raw.shape)}")
    saved_thresholds = state["ordinal_thresholds"].float().numpy()
    recalculated = np.asarray(get_train_quality_thresholds(task, 4))
    threshold_delta = np.abs(saved_thresholds - recalculated)
    critical = bool(np.max(threshold_delta) > 1e-6)
    log_ok, log_status = _validate_log(log_path, task, seed)
    if not log_ok:
        critical = True

    dataset_config, model_config = _configs(task, recalculated)
    _, loader = build_dataset(**dataset_config)
    model = build_model(**model_config)
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    predictions, labels, cosine_rows, logit_rows, probability_rows = [], [], [], [], []
    hard, expected, max_prob, margins, entropy = [], [], [], [], []
    cpu_rng = torch.get_rng_state()
    cuda_rng = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() else []
    )
    with torch.no_grad():
        protos = F.normalize(model.quality_prototypes, dim=1)
        for batch in loader:
            inputs, target = _prepare_batch(batch, device)
            prediction, info = model(inputs)
            embedding = info["quality_embedding"]
            cosine = embedding @ protos.t()
            logits = cosine / model.ordinal_prototype_temperature
            probability = F.softmax(logits, dim=1)
            top2 = torch.topk(probability, 2, dim=1)[0]
            predictions.extend(prediction.cpu().reshape(-1).tolist())
            labels.extend(target.cpu().reshape(-1).tolist())
            cosine_rows.append(cosine.cpu()); logit_rows.append(logits.cpu())
            probability_rows.append(probability.cpu())
            hard.extend(probability.argmax(1).cpu().tolist())
            grade_values = torch.arange(
                1, 5, device=device, dtype=probability.dtype
            )
            expected.extend((probability * grade_values).sum(1).cpu().tolist())
            max_prob.extend(top2[:, 0].cpu().tolist())
            margins.extend((top2[:, 0] - top2[:, 1]).cpu().tolist())
            entropy.extend((-(probability * probability.clamp_min(1e-12).log()).sum(1) / math.log(4)).cpu().tolist())
    prediction = np.asarray(predictions); label = np.asarray(labels)
    cosine = torch.cat(cosine_rows).numpy(); logits = torch.cat(logit_rows).numpy()
    probability = torch.cat(probability_rows).numpy()
    hard_counts = np.bincount(hard, minlength=4).tolist()
    true_grade = np.digitize(label, recalculated)
    true_counts = np.bincount(true_grade, minlength=4).tolist()
    proto = F.normalize(prototypes_raw, dim=1)
    sim = proto @ proto.t()
    offdiag = sim[~torch.eye(4, dtype=torch.bool)]
    geometric = float(offdiag.max()) >= .98
    soft = np.asarray(expected)
    score_std = float(prediction.std())
    score_range = float(prediction.max() - prediction.min())
    slope, intercept = np.polyfit(prediction, label, 1)
    divisor = float(normalization[task]["divisor"])
    train_norm = np.asarray([v for _, v in read_labels(task, True)])
    test_norm = np.asarray([v for _, v in read_labels(task, False)])
    normalized_mean_shift = abs(test_norm.mean() - train_norm.mean())
    distribution_shift = bool(
        normalized_mean_shift / max(train_norm.std(), 1e-12) > 0.5
    )
    row = {"task": task, "seed": seed, "method": entry["method"],
           "checkpoint": entry["checkpoint"], "log_status": log_status,
           "critical": critical, "normalization_divisor": divisor,
           "normalization_raw_column": expected_column,
           "normalization_status": "same_scale_train_test",
           "action_config": entry["config"],
           "action_config_status": "matched",
           "checkpoint_task_metadata": "unavailable_in_legacy_state_dict",
           "checkpoint_seed_metadata": "unavailable_in_legacy_state_dict",
           "label_distribution_shift": distribution_shift,
           "prototype_count": 4, "prototype_dim": 128}
    row.update(_stats(train_norm * divisor, "train_raw")); row.update(_stats(train_norm, "train_norm"))
    row.update(_stats(test_norm * divisor, "test_raw")); row.update(_stats(test_norm, "test_norm"))
    for i in range(3):
        row[f"saved_q{i+1}"] = float(saved_thresholds[i]); row[f"recomputed_q{i+1}"] = float(recalculated[i]); row[f"threshold_abs_delta_q{i+1}"] = float(threshold_delta[i])
    for i in range(4):
        row[f"true_grade_{i+1}_count"] = true_counts[i]; row[f"hard_grade_{i+1}_count"] = hard_counts[i]
    row.update(_stats(soft, "expected_grade")); row.update(_stats(max_prob, "max_probability")); row.update(_stats(margins, "top2_margin")); row.update(_stats(entropy, "prototype_entropy"))
    systematic_highest_advantage = bool(
        logits[:, -1].mean() > np.max(logits[:, :-1].mean(axis=0))
    )
    row.update({"srcc": float(spearmanr(prediction, label)[0]), "mse": float(np.mean((prediction-label)**2)), "mae": float(np.mean(np.abs(prediction-label))), "signed_bias": float(np.mean(prediction-label)), "prediction_mean": float(prediction.mean()), "prediction_std": score_std, "prediction_min": float(prediction.min()), "prediction_max": float(prediction.max()), "ground_truth_mean": float(label.mean()), "ground_truth_std": float(label.std()), "calibration_slope": float(slope), "calibration_intercept": float(intercept), "calibration_status": "diagnostic_only_test_fitted", "max_prototype_cosine": float(offdiag.max()), "geometric_collapse": geometric, "occupancy_collapse": occupancy_collapsed(hard_counts), "soft_collapse": float(soft.std()) < .10, "score_collapse": score_std < .02 or score_range < .05, "highest_grade_systematic_logit_advantage": systematic_highest_advantage})
    logits_output = []
    for grade in range(4):
        logits_output.append({"task": task, "seed": seed, "grade": grade + 1, "mean_cosine_similarity": float(cosine[:, grade].mean()), "mean_logit": float(logits[:, grade].mean()), "mean_probability": float(probability[:, grade].mean()), "hard_count": hard_counts[grade]})
    # Reload consistency on the same fixed test inputs.
    before = prediction.copy(); model.load_state_dict(_load_state_dict(str(checkpoint)))
    torch.set_rng_state(cpu_rng)
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_rng)
    after = []
    with torch.no_grad():
        for batch in loader:
            inputs, _ = _prepare_batch(batch, device); after.extend(model(inputs)[0].cpu().reshape(-1).tolist())
    if not np.array_equal(before, np.asarray(after)):
        row["critical"] = True; row["reload_consistent"] = False
    else:
        row["reload_consistent"] = True
    return row, logits_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    experiments = manifest["experiments"]
    keys = [(e["task"], int(e["seed"]), e["method"]) for e in experiments]
    if len(experiments) != 18 or len(set(keys)) != 18:
        raise ValueError("manifest must contain 18 unique task/seed ordered runs")
    root, output = Path(args.root).resolve(), Path(args.output_dir)
    occupancy, logits = [], []
    for entry in experiments:
        try:
            row, grade_rows = _evaluate(
                entry, root, manifest["normalization"]
            )
        except FileNotFoundError as error:
            row = {
                "task": entry["task"],
                "seed": int(entry["seed"]),
                "method": entry["method"],
                "checkpoint": entry["checkpoint"],
                "availability": "checkpoint unavailable",
                "unavailable_reason": str(error),
                "critical": False,
            }
            grade_rows = []
        else:
            row["availability"] = "available"
        occupancy.append(row); logits.extend(grade_rows)
        print(
            f"audited {entry['task']} seed={entry['seed']} "
            f"availability={row['availability']} "
            f"critical={row['critical']}"
        )
    available = [
        row for row in occupancy
        if row["availability"] == "available"
    ]
    collapse = [{k: row[k] for k in ("task", "seed", "label_distribution_shift", "max_prototype_cosine", "geometric_collapse", "occupancy_collapse", "soft_collapse", "score_collapse", "highest_grade_systematic_logit_advantage", "critical", "reload_consistent")} for row in available]
    same = []
    for row in occupancy:
        common = {k: row[k] for k in ("task", "seed", "method")}
        if row["availability"] != "available":
            for role in (
                    "best_coef_checkpoint", "last_checkpoint",
                    "best_validation_checkpoint"):
                same.append({
                    **common, "checkpoint_role": role,
                    "availability": "checkpoint unavailable",
                })
            continue
        metrics = {k: row[k] for k in ("srcc", "mse", "mae", "signed_bias", "prediction_mean", "prediction_std", "prediction_min", "prediction_max", "ground_truth_mean", "ground_truth_std", "calibration_slope", "calibration_intercept", "calibration_status")}
        same.append({**common, "checkpoint_role": "best_coef_checkpoint", "availability": "available", **metrics})
        same.append({**common, "checkpoint_role": "last_checkpoint", "availability": "checkpoint unavailable"})
        same.append({**common, "checkpoint_role": "best_validation_checkpoint", "availability": "checkpoint unavailable"})
    macro = []
    for seed in (0, 1, 2):
        seed_rows = [r for r in available if r["seed"] == seed]
        for group, tasks in (("FIS-V", ("TES", "PCS")), ("RG", ("Ball", "Clubs", "Hoop", "Ribbon")), ("Overall", ACTIONS)):
            values = [r["srcc"] for r in seed_rows if r["task"] in tasks]
            macro.append({
                "seed": seed, "group": group,
                "task_count": len(values),
                "complete": len(values) == len(tasks),
                "macro_arithmetic": (
                    float(np.mean(values)) if values else "unavailable"
                ),
                "macro_fisher": (
                    fisher_mean(values) if values else "unavailable"
                ),
            })
    _write_csv(output / "grade_occupancy_by_task_seed.csv", occupancy)
    _write_csv(output / "prototype_logits_by_task_seed.csv", logits)
    _write_csv(output / "collapse_summary.csv", collapse)
    _write_csv(output / "same_checkpoint_metrics.csv", same)
    _write_csv(output / "macro_srcc_comparison.csv", macro)
    critical = [r for r in available if r["critical"]]
    missing = [
        r for r in occupancy
        if r["availability"] != "available"
    ]
    (output / "audit_status.json").write_text(json.dumps({"critical_count": len(critical), "critical_runs": [{"task": r["task"], "seed": r["seed"]} for r in critical], "unavailable_count": len(missing), "unavailable_runs": [{"task": r["task"], "seed": r["seed"], "checkpoint": r["checkpoint"]} for r in missing]}, indent=2) + "\n", encoding="utf-8")
    pcs_rows = [row for row in available if row["task"] == "PCS"]
    pcs_lines = []
    for row in pcs_rows:
        if row["critical"]:
            conclusion = "阈值、任务/seed映射或重载一致性存在Critical错误"
        elif row["occupancy_collapse"] and not row["soft_collapse"]:
            conclusion = "hard occupancy collapse，但soft expected grade仍连续"
        elif row["occupancy_collapse"] and row["soft_collapse"]:
            conclusion = "hard occupancy collapse与soft collapse同时存在"
        elif row["label_distribution_shift"]:
            conclusion = "主要表现为train/test标签分布偏移"
        else:
            conclusion = "未检测到预定义collapse或尺度错误"
        pcs_lines.append(
            f"- seed {row['seed']}: {conclusion}。"
        )
    if not pcs_lines:
        pcs_lines.append("- checkpoint unavailable，不能给出PCS最终分类。")
    summary = """# Ordered Prototype 结果审计摘要

## 判定阈值

- Geometric Collapse：任意非对角 prototype cosine >= 0.98。
- Occupancy Collapse：超过 90% 测试样本落入同一 hard prototype。
- Soft Collapse：soft expected grade 标准差 < 0.10。
- Score Collapse：回归预测标准差 < 0.02 或范围 < 0.05。
- 标签分布偏移：train/test 归一化均值差超过 train 标准差的 0.5 倍。

这些阈值是审计规则，不是训练超参数。

## PCS 专项结论

""" + "\n".join(pcs_lines) + "\n"
    (output / "audit_summary.md").write_text(
        summary, encoding="utf-8"
    )
    if critical:
        raise SystemExit("CRITICAL audit failures detected; stop before training")
    if missing:
        raise SystemExit(
            "historical checkpoints unavailable; audit incomplete; "
            "stop before training"
        )


if __name__ == "__main__":
    main()
