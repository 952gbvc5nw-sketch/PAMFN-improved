#!/usr/bin/env python3
"""Audit CMSR-v1 assets before running transfer diagnostics."""

import argparse
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import read_labels  # noqa: E402
from models.cmsr import CMSRPretrainer  # noqa: E402
from pipeline import train_loop  # noqa: E402
from pipeline_cmsr import _load_checkpoint, go_cmsr_stage_a  # noqa: E402
from pipeline_cmsr_transfer import (  # noqa: E402
    _encoder_hash,
    _score_head_hash,
    parameter_role,
)
from utils.reproducibility import (  # noqa: E402
    canonical_hash,
    file_sha256,
    state_dict_sha256,
)


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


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


def component_hash(state, prefix):
    return state_dict_sha256(
        state, include=lambda name: name.startswith(prefix)
    )


def source_location(value):
    path = Path(inspect.getsourcefile(value)).resolve()
    try:
        path = path.relative_to(ROOT)
    except ValueError:
        pass
    return "{}:{}".format(path.as_posix(), inspect.getsourcelines(value)[1])


def audit_ids(task, output):
    labels = sorted(read_labels(task, True))
    values = np.asarray([value for _, value in labels], dtype=np.float64)
    thresholds = np.quantile(values, (0.25, 0.50, 0.75)).tolist()
    buckets = {grade: [] for grade in range(4)}
    for sample_id, value in labels:
        grade = int(np.searchsorted(thresholds, value, side="right"))
        buckets[grade].append(sample_id)
    selected = []
    for grade in range(4):
        selected.extend(buckets[grade][:8])
    if len(selected) < 32:
        used = set(selected)
        selected.extend(
            sample_id for sample_id, _ in labels
            if sample_id not in used
        )
        selected = selected[:32]
    if len(selected) != 32:
        raise RuntimeError("CMSR_TRANSFER_AUDIT_SAMPLE_COUNT_TOO_SMALL: " + task)
    digest = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    payload = {
        "task": task,
        "source_split": "official_train_only",
        "selection": "normalized_label_quartiles_then_lexicographic_id",
        "per_grade": 8,
        "thresholds": thresholds,
        "sample_ids": selected,
        "sample_ids_hash": digest,
        "labels_used_for_diagnostic_selection_only": True,
    }
    path = output / "audit_ids_{}.json".format(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload, path


def safe_load(path):
    if not path.is_file():
        return None, "missing"
    try:
        return _load_checkpoint(path), "ok"
    except Exception as error:  # Audit must report rather than hide corruption.
        return None, "load_error:{}".format(type(error).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mechanism_root", default="results/cmsr_mechanism_seed0"
    )
    parser.add_argument(
        "--stage_a_root", default="results/cmsr_stage_a_seed0"
    )
    parser.add_argument(
        "--replay_root", default="results/cmsr_transfer_diagnosis_seed0/replay"
    )
    parser.add_argument(
        "--output_dir", default="reports/cmsr_transfer"
    )
    args = parser.parse_args()
    mechanism_root = Path(args.mechanism_root)
    stage_root = Path(args.stage_a_root)
    replay_root = Path(args.replay_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    critical = []
    replay_required = []

    for task in TASKS:
        ids, ids_path = audit_ids(task, output)
        cmsr_path = (
            mechanism_root / task / "cmsr_pretrain"
            / "cmsr_pretrain_final.pt"
        )
        temporal_path = (
            mechanism_root / task / "temporal_pretrain"
            / "temporal_recovery_pretrain_final.pt"
        )
        trace_path = mechanism_root / task / "cmsr_pretrain" / "pretrain_trace.json"
        best_path = stage_root / task / "cmsr" / "best_coef.pt"
        result_path = stage_root / task / "cmsr" / "stage_a_result.json"
        final_path = replay_root / task / "replay_final.pt"
        assets = {
            "cmsr_pretrain": cmsr_path,
            "temporal_pretrain": temporal_path,
            "supervised_best": best_path,
            "supervised_result": result_path,
            "supervised_final_replay": final_path,
            "pretrain_trace": trace_path,
        }
        loaded = {}
        statuses = {}
        for name, path in assets.items():
            if path.suffix == ".json":
                if path.is_file():
                    try:
                        loaded[name] = json.loads(path.read_text(encoding="utf-8"))
                        statuses[name] = "ok"
                    except Exception as error:
                        loaded[name] = None
                        statuses[name] = "load_error:{}".format(type(error).__name__)
                else:
                    loaded[name] = None
                    statuses[name] = "missing"
            else:
                loaded[name], statuses[name] = safe_load(path)

        for name in (
                "cmsr_pretrain", "temporal_pretrain",
                "supervised_best", "supervised_result", "pretrain_trace"):
            if statuses[name] != "ok":
                critical.append("{}:{}:{}".format(task, name, statuses[name]))
        if statuses["supervised_final_replay"] != "ok":
            replay_required.append(task)

        cmsr = loaded.get("cmsr_pretrain")
        temporal = loaded.get("temporal_pretrain")
        best = loaded.get("supervised_best")
        final = loaded.get("supervised_final_replay")
        trace = loaded.get("pretrain_trace") or {}
        result = loaded.get("supervised_result") or {}
        if cmsr is not None:
            if cmsr.get("task") != task or int(cmsr.get("seed", -1)) != 0:
                critical.append("{}:cmsr_pretrain_identity".format(task))
            system_state = cmsr.get("system_state_dict", {})
            supervised_state = cmsr.get("supervised_pamfn_state_dict", {})
            cmsr_hashes = {
                "encoder_hash": state_dict_sha256(
                    system_state,
                    include=lambda name: (
                        name.startswith("pamfn.")
                        and not name.startswith("pamfn.fc.")
                    ),
                ),
                "decoder_hash": component_hash(system_state, "recovery_heads."),
                "target_embedding_hash": component_hash(
                    system_state, "target_embeddings."
                ),
                "mask_token_hash": component_hash(system_state, "mask_tokens."),
                "supervised_encoder_hash": _encoder_hash(supervised_state),
                "supervised_score_head_hash": _score_head_hash(supervised_state),
            }
        else:
            cmsr_hashes = {}
        if temporal is not None and (
                temporal.get("task") != task
                or int(temporal.get("seed", -1)) != 0):
            critical.append("{}:temporal_pretrain_identity".format(task))
        if result and (
                result.get("task") != task
                or int(result.get("seed", -1)) != 0):
            critical.append("{}:stage_a_identity".format(task))

        common = {
            "task": task,
            "seed": 0,
            "audit_ids_path": str(ids_path),
            "audit_ids_hash": ids["sample_ids_hash"],
            "config_hash": trace.get("config_hash", ""),
            "feature_hash": canonical_hash(
                trace.get("dataset_feature_hashes", {})
            ) if trace.get("dataset_feature_hashes") else "",
            "train_label_hash": trace.get("train_label_hash", ""),
            "rgb_feature_hash": trace.get("dataset_feature_hashes", {}).get("rgb", ""),
            "flow_feature_hash": trace.get("dataset_feature_hashes", {}).get("flow", ""),
            "audio_feature_hash": trace.get("dataset_feature_hashes", {}).get("audio", ""),
            "initial_pamfn_hash": (
                cmsr.get("pretrain_initial_pamfn_hash", "") if cmsr else ""
            ),
        }
        for asset_name, path in assets.items():
            row = {
                **common,
                "asset": asset_name,
                "path": str(path),
                "status": statuses[asset_name],
            }
            if asset_name == "cmsr_pretrain":
                row.update(cmsr_hashes)
            elif asset_name == "temporal_pretrain" and temporal is not None:
                state = temporal.get("supervised_pamfn_state_dict", {})
                row.update({
                    "encoder_hash": _encoder_hash(state),
                    "score_head_hash": _score_head_hash(state),
                })
            elif asset_name == "supervised_best" and best is not None:
                row.update({
                    "encoder_hash": _encoder_hash(best),
                    "score_head_hash": _score_head_hash(best),
                })
            elif asset_name == "supervised_final_replay" and final is not None:
                state = final.get("pamfn_state_dict", final)
                row.update({
                    "encoder_hash": _encoder_hash(state),
                    "score_head_hash": _score_head_hash(state),
                })
            rows.append(row)

    write_csv(output / "asset_audit.csv", rows)
    decision = (
        "CRITICAL" if critical
        else "REPLAY_REQUIRED" if replay_required
        else "READY"
    )
    gate = {
        "decision": decision,
        "critical_issues": critical,
        "replay_required_tasks": replay_required,
        "base_initial_state": (
            "deterministically reconstructed from the unchanged PAMFN "
            "constructor; hash must equal pretrain_initial_pamfn_hash"
        ),
    }
    (output / "asset_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )

    role_source = inspect.getsource(parameter_role)
    report = """# CMSR 迁移诊断代码与资产审计

## 冻结结论

CMSR v1 的 Legacy 结果保持不变。本轮产物只用于解释迁移失败，不替换历史性能表。

## checkpoint 数据流

1. `models/cmsr.py::CMSRPretrainer` 将 PAMFN、冻结目标 embedding、mask token 和恢复 decoder 一起保存到 CMSR 预训练 checkpoint。
2. `pipeline_cmsr.py::go_cmsr_stage_a` 只把 `supervised_pamfn_state_dict` 载入 PAMFN，并只保存 Best Coef 的 PAMFN state_dict。
3. 历史 Stage A 未保存 final epoch。因此只能在完全相同的 Legacy 训练路径上重放，并强制核对训练样本顺序、裁剪轨迹、Best Coef、Best Avg 和 Best state hash。
4. 恢复保留诊断固定使用 P0 checkpoint 的 decoder 和 target embedding，只替换 P0/P1/P2 PAMFN 状态。

## 梯度边界

- Score-only：`pamfn.fc.*`
- Recovery-only：`recovery_heads.*`、`mask_tokens.*`
- Frozen target：`target_embeddings.*`
- Frozen RGB/Flow：`pamfn.model_r.*`、`pamfn.model_f.*`
- Shared：Audio trainable branch、mixed branch、MSFD、AFM、CMFD 和 trainable embedding。

自动分类函数如下（正式运行还会输出逐参数 CSV）：

```python
{role_source}
```

## 固定审计样本

每个任务只从官方训练集按归一化标签四分位各取 8 个样本，共 32 个。标签只用于选择诊断样本，不参与恢复损失或测试指标。

## 当前资产门控

- decision: `{decision}`
- critical issues: `{critical}`
- tasks requiring exact replay: `{replay}`
    """.format(
        role_source=role_source.rstrip(), decision=decision,
        critical=critical, replay=replay_required,
    )
    report += """

## Source locations

| Semantics | File and line |
|---|---|
| Label reading and normalization | `{}` |
| CMSR system, decoder, and frozen targets | `{}` |
| CMSR v1 Legacy scoring and Best checkpoint | `{}` |
| Original Legacy epoch/test/checkpoint loop | `{}` |
| Shared-parameter role classifier | `{}` |
""".format(
        source_location(read_labels),
        source_location(CMSRPretrainer),
        source_location(go_cmsr_stage_a),
        source_location(train_loop),
        source_location(parameter_role),
    )
    (output / "code_audit.md").write_text(report, encoding="utf-8")
    print("CMSR_TRANSFER_ASSET_{}".format(decision))
    if critical:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
