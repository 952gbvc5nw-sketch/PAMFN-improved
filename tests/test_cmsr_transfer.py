import json
import csv
import sys

import pytest
import numpy as np
import torch
import torch.nn as nn

from pipeline_cmsr_transfer import (
    _encoder_hash,
    _freeze_encoder_forward_hook,
    _gradient_stats,
    _json_default,
    _pamfn_state,
    _read_audit_ids,
    _snapshot_payload,
    parameter_role,
)


def test_parameter_roles_cover_the_frozen_diagnostic_boundary():
    assert parameter_role("pamfn.fc.1.weight") == (
        "score_only", "score_head"
    )
    assert parameter_role("recovery_heads.V.layers.1.weight") == (
        "recovery_only", "recovery_decoder"
    )
    assert parameter_role("mask_tokens.A") == (
        "recovery_only", "mask_token"
    )
    assert parameter_role("target_embeddings.V.0.weight") == (
        "frozen_target", "frozen_target_embedding"
    )
    assert parameter_role("pamfn.model_r.stage1.0.weight")[0] == (
        "frozen_backbone"
    )
    assert parameter_role("pamfn.model_f.stage1.0.weight")[0] == (
        "frozen_backbone"
    )
    assert parameter_role("pamfn.model_a.embedding.0.weight") == (
        "shared", "embedding"
    )
    assert parameter_role("pamfn.model_a.stage1.0.weight") == (
        "shared", "audio_trainable_part"
    )
    assert parameter_role("pamfn.stage1.s_fusion.proj.0.weight") == (
        "shared", "MSFD"
    )
    assert parameter_role("pamfn.stage1.f_fusion.proj1.0.0.weight") == (
        "shared", "AFM"
    )
    assert parameter_role("pamfn.stage1.f_fusion.policy.0.weight") == (
        "shared", "CMFD"
    )
    assert parameter_role("pamfn.stage1.conv.0.weight") == (
        "shared", "mixed_branch"
    )


def test_gradient_stats_detect_opposite_shared_gradients():
    score = [torch.tensor([1.0, 2.0])]
    recovery = [torch.tensor([-1.0, -2.0])]
    overall, modules, parameters = _gradient_stats(
        score, recovery, ["weight"], ["mixed_branch"]
    )
    assert overall["cosine"] == pytest.approx(-1.0)
    assert overall["conflict"] is True
    assert modules[0]["conflict"] is True
    assert parameters[0]["score_gradient_missing"] is False


def test_gradient_stats_treats_one_sided_unused_parameter_as_zero():
    overall, _, parameters = _gradient_stats(
        [None], [torch.tensor([1.0])], ["weight"], ["MSFD"]
    )
    assert overall["score_norm"] == 0.0
    assert overall["recovery_norm"] == 1.0
    assert overall["cosine"] == 0.0
    assert parameters[0]["score_gradient_missing"] is True


def test_encoder_hash_ignores_score_head_but_not_encoder():
    first = {
        "encoder.weight": torch.tensor([1.0]),
        "fc.weight": torch.tensor([2.0]),
    }
    second = {
        "encoder.weight": torch.tensor([1.0]),
        "fc.weight": torch.tensor([9.0]),
    }
    third = {
        "encoder.weight": torch.tensor([3.0]),
        "fc.weight": torch.tensor([2.0]),
    }
    assert _encoder_hash(first) == _encoder_hash(second)
    assert _encoder_hash(first) != _encoder_hash(third)


class TinyProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.BatchNorm1d(2), nn.Dropout(0.5))
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 1))

    def forward(self, value):
        return self.fc(self.encoder(value))


def test_frozen_probe_hook_keeps_encoder_eval_and_head_train():
    model = TinyProbe()
    model.register_forward_pre_hook(_freeze_encoder_forward_hook)
    model.train()
    model(torch.ones(4, 2))
    assert model.training is True
    assert model.encoder.training is False
    assert model.fc.training is True


def test_snapshot_payload_contains_cpu_state_and_hashes():
    model = TinyProbe()
    payload = _snapshot_payload(model, "Ball", 0, 4, 0.25)
    assert payload["task"] == "Ball"
    assert payload["epoch"] == 4
    assert payload["diagnostic_only"] is True
    assert all(not value.is_cuda for value in payload["pamfn_state_dict"].values())
    assert payload["encoder_hash"]
    assert payload["score_head_hash"]


def test_pamfn_state_accepts_raw_and_wrapped_states():
    state = {"weight": torch.tensor([1.0])}
    assert _pamfn_state(state) is state
    assert _pamfn_state({"pamfn_state_dict": state}) is state
    assert _pamfn_state({"state_dict": state}) is state


def test_numpy_scalar_is_json_serializable_for_replay_checks():
    assert _json_default(np.bool_(True)) is True
    assert _json_default(np.float64(1.25)) == 1.25


def test_audit_ids_require_exactly_32_unique_training_ids(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({
        "task": "TES",
        "sample_ids": ["id{:02d}".format(index) for index in range(32)],
        "sample_ids_hash": "hash",
    }), encoding="utf-8")
    assert len(_read_audit_ids(path, "TES")["sample_ids"]) == 32
    with pytest.raises(ValueError, match="TASK_MISMATCH"):
        _read_audit_ids(path, "PCS")


def test_audit_ids_reject_duplicates(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({
        "task": "TES",
        "sample_ids": ["same"] * 32,
        "sample_ids_hash": "hash",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="32_UNIQUE"):
        _read_audit_ids(path, "TES")


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_transfer_summarizer_applies_both_hard_gates(tmp_path, monkeypatch):
    from tools import summarize_cmsr_transfer as summary

    root = tmp_path / "results"
    stage = tmp_path / "stage"
    report = tmp_path / "report"
    gains = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
    forget = (30.0, 25.0, 20.0, 10.0, 5.0, 0.0)
    for task, gain, forgotten in zip(summary.TASKS, gains, forget):
        for method, best_avg in (("base", 70.0), ("cmsr", 70.0 + gain)):
            path = stage / task / method / "stage_a_result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "task": task, "seed": 0,
                "best_coef": best_avg,
                "best_avg_coef": best_avg,
            }), encoding="utf-8")
        for mode, best in (
                ("base", 70.0),
                ("temporal_recovery", 70.5),
                ("cmsr", 71.0)):
            path = (
                root / "frozen_probe" / task / mode
                / "frozen_probe_result.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "best_coef": best,
                "best_avg_coef": best,
                "same_checkpoint": {
                    "epoch": 1, "mse": 0.01, "mae": 0.08,
                    "signed_bias": 0.01, "prediction_std": 0.1,
                    "score_collapse": False,
                },
                "initial_pamfn_hash": "initial-" + task,
                "initial_score_head_hash": "head-" + task,
                "loaded_encoder_hash": mode + "-encoder",
                "trained_encoder_hash": mode + "-encoder",
                "supervised_train_order_hash": "order-" + task,
                "supervised_crop_trace_hash": "crop-" + task,
                "trainable_parameters": 10,
            }), encoding="utf-8")
        _write_csv(
            root / "retention" / task / "recovery_retention.csv",
            [
                {
                    "task": task,
                    "state": "supervised_best",
                    "target_modality": "overall",
                    "forget_percent": forgotten * 0.8,
                },
                {
                    "task": task,
                    "state": "supervised_final",
                    "target_modality": "overall",
                    "forget_percent": forgotten,
                },
            ],
        )
        conflict_dir = root / "conflict" / task
        _write_csv(
            conflict_dir / "gradient_conflict_batches.csv",
            [{"task": task, "state": "supervised_final", "cosine": -0.1}],
        )
        _write_csv(
            conflict_dir / "gradient_conflict_modules.csv",
            [{
                "task": task,
                "state": "supervised_final",
                "module_group": "MSFD",
                "cosine": -0.1,
                "conflict": True,
                "score_norm": 1.0,
                "recovery_norm": 0.5,
            }],
        )
        _write_csv(
            conflict_dir / "gradient_conflict_summary.csv",
            [{
                "task": task,
                "state": "supervised_final",
                "conflict_rate": 0.5,
            }],
        )
        _write_csv(
            conflict_dir / "trainable_parameter_audit.csv",
            [{"task": task, "parameter": "pamfn.tau", "role": "shared"}],
        )
    monkeypatch.setattr(sys, "argv", [
        "summarize_cmsr_transfer.py",
        "--root", str(root),
        "--stage_a_root", str(stage),
        "--output_dir", str(report),
    ])
    summary.main()
    gate = json.loads(
        (report / "transfer_diagnosis_gate.json").read_text(encoding="utf-8")
    )
    assert gate["decision"] == "CMSR_TRANSFER_DIAGNOSIS_PASS"
    assert gate["gate_1_frozen_probe"]["passed"] is True
    assert gate["gate_2_transfer_conflict"]["passed"] is True
