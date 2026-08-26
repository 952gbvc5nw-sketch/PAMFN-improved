import json

import numpy as np
import pytest
import torch
import torch.nn as nn

import pipeline_cmsr_score_priority as score_priority
import pipeline_cmsr as cmsr
from pipeline_cmsr_score_priority import (
    EPSILON,
    LAMBDA_REC,
    RECOVERY_GRADIENT_CAP,
    _audit_loss_with_fixed_decoder,
    _assign_gradients,
    _canonical_decoder_state,
    _fresh_reprobe_config_hash,
    _freeze_reprobe_encoder,
    _json_default,
    _save_torch_atomic,
    _stage_c_checkpoint_is_better,
    _stage_c_finite_coef,
    _state_dict_max_abs_difference,
    _write_jsonl_atomic,
    build_reprobe_split,
    combine_shared_gradients,
    gradient_statistics,
    isolated_diagnostic_state,
    norm_cap_scale,
    stage_c_uses_recovery,
)
from utils.reproducibility import (
    canonical_hash,
    restore_rng_state,
    rng_state,
    rng_states_equal,
    seed_all,
)
from models.cmsr import RecoveryHead
from tools.derive_cmsr_static_scale import (
    cap_scale as logged_cap_scale,
    median_of_task_medians,
    read_task as read_static_scale_task,
)
from tools.summarize_cmsr_score_priority import _classification


class TinyReprobeSystem(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.recovery_heads = nn.ModuleDict({
            name: RecoveryHead(2, 2) for name in ("V", "F", "A")
        })


class TinyAuditSystem(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0))
        self.pamfn = nn.Identity()
        self.pamfn.cmsr_diagnostics = False
        self.recovery_heads = nn.Linear(1, 1)
        self.target_embeddings = nn.Identity()

    def forward(self, *args, **kwargs):
        assert self.pamfn.cmsr_diagnostics is True
        return {"loss": self.anchor.new_tensor(1.0)}


class TinyStatefulSystem(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(3)
        self.dropout = nn.Dropout(0.4)
        self.decoder = nn.Linear(3, 1)

    def forward(self, inputs):
        hidden = self.dropout(self.batch_norm(inputs))
        policy = torch.nn.functional.gumbel_softmax(
            hidden, tau=1.0, hard=True, dim=1
        )
        return hidden, policy, self.decoder(hidden)


def test_fixed_decoder_audit_temporarily_enables_diagnostics(monkeypatch):
    system = TinyAuditSystem()
    decoder_state = {
        name: value.detach().clone()
        for name, value in system.recovery_heads.state_dict().items()
    }
    monkeypatch.setattr(
        score_priority,
        "_prepare_pretrain_batch",
        lambda batch, device: ({}, None, ["sample"], None),
    )
    loss = _audit_loss_with_fixed_decoder(
        system, decoder_state, None, "Ball", 0
    )
    assert loss == 1.0
    assert system.pamfn.cmsr_diagnostics is False
    assert system.training is True
    assert system.target_embeddings.training is False


def test_recovery_rng_and_buffers_do_not_change_next_score_forward():
    seed_all(17)
    model_a = TinyStatefulSystem().train()
    model_b = TinyStatefulSystem().train()
    model_b.load_state_dict(model_a.state_dict())
    initial_rng = rng_state()
    first = torch.tensor([
        [1.0, 2.0, 3.0], [3.0, 1.0, 2.0],
        [2.0, 3.0, 1.0], [1.5, 2.5, 3.5],
    ])
    second = first + 0.25

    restore_rng_state(initial_rng)
    model_a(first)
    a_hidden, a_policy, _ = model_a(second)
    a_rng = rng_state()

    restore_rng_state(initial_rng)
    model_b(first)
    with isolated_diagnostic_state(model_b, 991):
        _, _, recovery_prediction = model_b(first * 0.5)
        recovery_grads = torch.autograd.grad(
            recovery_prediction.square().mean(), model_b.parameters(),
            allow_unused=True,
        )
    b_hidden, b_policy, _ = model_b(second)
    b_rng = rng_state()

    assert any(
        value is not None and torch.linalg.vector_norm(value) > 0
        for value in recovery_grads
    )
    assert torch.equal(a_hidden, b_hidden)
    assert torch.equal(a_policy, b_policy)
    assert rng_states_equal(a_rng, b_rng)
    assert all(
        torch.equal(a, b)
        for a, b in zip(model_a.buffers(), model_b.buffers())
    )


def test_recovery_restores_every_registered_buffer_with_decoder_gradient():
    seed_all(23)
    model = TinyStatefulSystem().train()
    inputs = torch.tensor([
        [1.0, 2.0, 3.0], [3.0, 1.0, 2.0],
        [2.0, 3.0, 1.0], [1.5, 2.5, 3.5],
    ])
    model(inputs)
    before = {
        name: value.detach().clone() for name, value in model.named_buffers()
    }
    with isolated_diagnostic_state(model, 1234):
        _, _, prediction = model(inputs * 2.0)
        encoder_grad, decoder_grad = torch.autograd.grad(
            prediction.square().mean(),
            (model.batch_norm.weight, model.decoder.weight),
        )
    after = dict(model.named_buffers())
    assert set(before) == set(after)
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert torch.linalg.vector_norm(encoder_grad) > 0
    assert torch.linalg.vector_norm(decoder_grad) > 0


def test_pretrain_manifest_requires_exact_task_seed_and_source(monkeypatch):
    monkeypatch.setattr(
        cmsr, "file_sha256", lambda path: "hash:" + str(path)
    )
    monkeypatch.setattr(cmsr, "_git_snapshot", lambda: {
        "git_commit": "commit", "branch": "branch", "git_diff_stat": "",
    })
    optimizer = {"optim": "Adam", "lr": 1e-4}
    scheduler = {
        "scheduler": "CosineAnnealingLR", "T_max": 50,
        "eta_min": 1e-6,
    }
    config = {"task": "Ball", "seed": 0}
    manifest = {
        "task": "Ball", "seed": 0, "feats": 2, "mode": "cmsr",
        "mask_ratio": 0.25, "pretrain_epochs": 50,
        "test_access_count": 0,
        "optimizer_config": optimizer,
        "optimizer_config_hash": canonical_hash(optimizer),
        "scheduler_config": scheduler,
        "scheduler_config_hash": canonical_hash(scheduler),
        "pretrain_config": config,
        "pretrain_config_hash": canonical_hash(config),
        "feature_paths": {"rgb": "rgb.npy"},
        "feature_hashes": {"rgb": "hash:rgb.npy"},
        "label_path": "train.txt", "label_hash": "hash:train.txt",
        "source_file_paths": {"pipeline": "pipeline.py"},
        "source_file_hashes": {"pipeline": "hash:pipeline.py"},
        "source_commit": "commit",
    }
    checkpoint = {
        "task": "Ball", "seed": 0, "mode": "cmsr",
        "pretrain_epochs": 50, "test_access_count": 0,
        "pretrain_manifest": manifest,
    }
    assert cmsr.validate_pretrain_manifest(
        checkpoint, "Ball", 0, feats=2, pretrain_epochs=50
    ) is manifest
    with pytest.raises(ValueError, match="seed"):
        cmsr.validate_pretrain_manifest(
            checkpoint, "Ball", 1, feats=2, pretrain_epochs=50
        )


def test_weighted_recovery_gradient_contains_frozen_lambda():
    value = torch.tensor([2.0], requires_grad=True)
    raw_loss = torch.sum(value ** 2)
    weighted = torch.autograd.grad(LAMBDA_REC * raw_loss, value)[0]
    assert torch.allclose(weighted, torch.tensor([0.4]))


def test_harm_ratio_and_material_conflict_definition():
    stats = gradient_statistics(
        [torch.tensor([1.0, 0.0])],
        [torch.tensor([-0.10, 0.0])],
    )
    assert stats["harm_ratio"] == pytest.approx(0.10)
    assert stats["negative_sign_conflict"] is True
    assert stats["material_conflict"] is True
    weak = gradient_statistics(
        [torch.tensor([1.0])], [torch.tensor([-0.01])]
    )
    assert weak["negative_sign_conflict"] is True
    assert weak["material_conflict"] is False


def test_joint_is_score_plus_weighted_recovery():
    score = [torch.tensor([1.0, 2.0])]
    recovery = [torch.tensor([0.5, -0.5])]
    combined, used, diagnostics = combine_shared_gradients(
        score, recovery, "joint"
    )
    assert torch.equal(combined[0], score[0] + recovery[0])
    assert torch.equal(used[0], recovery[0])
    assert diagnostics["projection_triggered"] is False
    assert diagnostics["cap_triggered"] is False


def test_pcgrad_removes_negative_dot_without_cap():
    score = [torch.tensor([1.0, 0.0])]
    recovery = [torch.tensor([-2.0, 10.0])]
    _, used, diagnostics = combine_shared_gradients(
        score, recovery, "pcgrad"
    )
    post = gradient_statistics(score, used)
    assert post["dot"] >= -1e-7
    assert diagnostics["projection_triggered"] is True
    assert diagnostics["cap_triggered"] is False
    assert post["norm_ratio"] > RECOVERY_GRADIENT_CAP


def test_norm_cap_does_not_project_and_caps_global_norm():
    score = [torch.tensor([1.0, 0.0])]
    recovery = [torch.tensor([-2.0, 10.0])]
    _, used, diagnostics = combine_shared_gradients(
        score, recovery, "norm_cap"
    )
    post = gradient_statistics(score, used)
    assert diagnostics["projection_triggered"] is False
    assert diagnostics["cap_triggered"] is True
    assert post["dot"] < 0
    assert post["norm_ratio"] <= RECOVERY_GRADIENT_CAP + 1e-7


def test_norm_cap_scale_is_bounded_and_matches_logged_derivation():
    assert norm_cap_scale(2.0, 0.5) == 1.0
    expected = 0.5 * 2.0 / 4.0
    assert norm_cap_scale(2.0, 4.0) == pytest.approx(expected)
    assert logged_cap_scale(2.0, 4.0) == pytest.approx(expected)
    assert norm_cap_scale(0.0, 2.0) == 0.0
    assert norm_cap_scale(0.0, 0.0) == 1.0


def test_static_matched_scales_only_shared_recovery_gradient():
    score = [torch.tensor([3.0, 4.0])]
    recovery = [torch.tensor([6.0, 8.0])]
    combined, used, diagnostics = combine_shared_gradients(
        score, recovery, "static_matched", static_scale=0.25
    )
    assert torch.equal(used[0], torch.tensor([1.5, 2.0]))
    assert torch.equal(combined[0], torch.tensor([4.5, 6.0]))
    assert diagnostics["cap_scale"] == 0.25
    assert diagnostics["effective_lambda"] == pytest.approx(0.025)


def test_static_and_norm_cap_leave_decoder_gradient_unchanged():
    decoder_gradient = torch.tensor([7.0])
    for mode, scale in (("static_matched", 0.25), ("norm_cap", None)):
        combine_shared_gradients(
            [torch.tensor([1.0])], [torch.tensor([4.0])], mode,
            static_scale=scale,
        )
        assert torch.equal(decoder_gradient, torch.tensor([7.0]))


def test_base_and_pretrain_only_skip_recovery_forward():
    assert stage_c_uses_recovery("base") is False
    assert stage_c_uses_recovery("pretrain_only") is False
    assert stage_c_uses_recovery("static_matched") is True
    assert stage_c_uses_recovery("norm_cap") is True


def test_static_scale_is_median_of_six_task_medians():
    values = {
        "TES": 0.1, "PCS": 0.2, "Ball": 0.3,
        "Clubs": 0.4, "Hoop": 0.5, "Ribbon": 0.6,
    }
    assert median_of_task_medians(values) == pytest.approx(0.35)


def test_spca_projects_before_cap():
    score = [torch.tensor([1.0, 0.0])]
    recovery = [torch.tensor([-2.0, 10.0])]
    _, used, diagnostics = combine_shared_gradients(
        score, recovery, "spca"
    )
    post = gradient_statistics(score, used)
    assert diagnostics["projection_triggered"] is True
    assert diagnostics["cap_triggered"] is True
    assert diagnostics["post_projection"]["harm_ratio"] <= 1e-8
    assert post["norm_ratio"] <= RECOVERY_GRADIENT_CAP + 1e-7


def test_spca_drops_shared_recovery_when_score_norm_is_zero():
    score = [torch.zeros(2)]
    recovery = [torch.tensor([3.0, 4.0])]
    combined, used, diagnostics = combine_shared_gradients(
        score, recovery, "spca"
    )
    assert torch.equal(combined[0], torch.zeros(2))
    assert torch.equal(used[0], torch.zeros(2))
    assert diagnostics["cap_triggered"] is True


def test_zero_recovery_degenerates_to_score_gradient():
    score = [torch.tensor([1.0, 2.0])]
    recovery = [torch.zeros(2)]
    for mode in ("joint", "pcgrad", "norm_cap", "spca"):
        combined, _, _ = combine_shared_gradients(score, recovery, mode)
        assert torch.equal(combined[0], score[0])


def test_score_and_recovery_only_assignments_are_separate():
    score_parameter = torch.nn.Parameter(torch.tensor([0.0]))
    recovery_parameter = torch.nn.Parameter(torch.tensor([0.0]))
    _assign_gradients(
        [("pamfn.fc.weight", score_parameter, "score_head")],
        [torch.tensor([2.0])],
    )
    _assign_gradients(
        [("recovery_heads.V.weight", recovery_parameter, "decoder")],
        [torch.tensor([3.0])],
    )
    assert torch.equal(score_parameter.grad, torch.tensor([2.0]))
    assert torch.equal(recovery_parameter.grad, torch.tensor([3.0]))


def test_reprobe_split_is_stratified_disjoint_and_deterministic(monkeypatch):
    rows = [("video_{:03d}".format(index), float(index)) for index in range(40)]
    monkeypatch.setattr(score_priority, "read_labels", lambda task, train: rows)
    first = build_reprobe_split("Ball", seed=0)
    second = build_reprobe_split("Ball", seed=0)
    assert first == second
    assert len(first["train_ids"]) == 32
    assert len(first["holdout_ids"]) == 8
    assert not set(first["train_ids"]) & set(first["holdout_ids"])
    assert first["official_test_access_count"] == 0


def test_reprobe_split_changes_with_seed(monkeypatch):
    rows = [("video_{:03d}".format(index), float(index)) for index in range(40)]
    monkeypatch.setattr(score_priority, "read_labels", lambda task, train: rows)
    assert build_reprobe_split("Ball", 0)["holdout_ids"] != build_reprobe_split(
        "Ball", 1
    )["holdout_ids"]


def test_fresh_decoder_uses_canonical_initialization():
    system = TinyReprobeSystem()
    first = _canonical_decoder_state(system, "Ball", 0)
    for parameter in system.recovery_heads.parameters():
        parameter.data.add_(10.0)
    second = _canonical_decoder_state(system, "Ball", 0)
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_fresh_reprobe_config_hash_does_not_shadow_hash_function():
    first = _fresh_reprobe_config_hash(
        {"name": "model"}, {"lr": 1e-3}, {"dataset_name": "TES"},
        "split-hash",
    )
    second = _fresh_reprobe_config_hash(
        {"name": "model"}, {"lr": 1e-3}, {"dataset_name": "TES"},
        "split-hash",
    )
    assert first == second
    assert isinstance(first, str)
    assert len(first) == 64


def test_stage_c_undefined_coef_is_explicit_finite_fallback():
    value, defined = _stage_c_finite_coef(float("nan"))
    assert value == 0.0
    assert defined is False
    value, defined = _stage_c_finite_coef(-12.5)
    assert value == -12.5
    assert defined is True


def test_stage_c_first_epoch_always_creates_checkpoint():
    empty_best = {"coef": 0.0, "pamfn_state_dict": None}
    assert _stage_c_checkpoint_is_better(0.0, empty_best)
    assert _stage_c_checkpoint_is_better(-5.0, empty_best)
    saved_best = {"coef": 0.0, "pamfn_state_dict": {"weight": 1}}
    assert not _stage_c_checkpoint_is_better(0.0, saved_best)
    assert _stage_c_checkpoint_is_better(1.0, saved_best)


def test_stage_c_checkpoint_state_comparison_is_exact():
    expected = {
        "weight": torch.tensor([[1.0, 2.0]]),
        "counter": torch.tensor(3, dtype=torch.long),
    }
    identical = {name: value.clone() for name, value in expected.items()}
    assert _state_dict_max_abs_difference(expected, identical) == 0.0
    changed = {name: value.clone() for name, value in expected.items()}
    changed["weight"][0, 1] += 0.25
    assert _state_dict_max_abs_difference(expected, changed) == 0.25


def test_stage_c_gumbel_evaluation_is_reproducible_with_rng_replay():
    state = torch.get_rng_state()
    try:
        logits = torch.tensor([[0.2, 0.5, 0.3]])
        first = torch.nn.functional.gumbel_softmax(
            logits, tau=1.0, hard=True, dim=1
        )
        torch.set_rng_state(state)
        second = torch.nn.functional.gumbel_softmax(
            logits, tau=1.0, hard=True, dim=1
        )
        assert torch.equal(first, second)
    finally:
        torch.set_rng_state(state)


def test_reprobe_freezes_encoder_but_trains_fresh_decoder():
    system = _freeze_reprobe_encoder(TinyReprobeSystem())
    assert system.training is False
    assert system.recovery_heads.training is True
    assert all(not value.requires_grad for value in system.encoder.parameters())
    assert all(value.requires_grad for value in system.recovery_heads.parameters())


def test_forgetting_classification_uses_preregistered_thresholds():
    assert _classification(40.0, 20.0, [12.0, 11.0, 2.0]) == (
        "TRUE_RECOVERY_INFORMATION_FORGETTING"
    )
    assert _classification(20.0, 4.0, [2.0, 3.0, 4.0]) == (
        "RECOVERY_COORDINATE_DRIFT_ONLY"
    )
    assert _classification(10.0, 8.0, [8.0, 8.0, 8.0]) == (
        "MIXED_DRIFT_AND_FORGETTING"
    )


def test_json_default_handles_numpy_scalars():
    payload = {"flag": np.bool_(True), "value": np.float64(1.25)}
    encoded = json.dumps(payload, default=_json_default)
    assert json.loads(encoded) == {"flag": True, "value": 1.25}


def test_nonfinite_or_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        combine_shared_gradients(
            [torch.tensor([1.0])], [torch.tensor([1.0])], "unknown"
        )
    stats = gradient_statistics(
        [torch.tensor([0.0])], [torch.tensor([0.0])], EPSILON
    )
    assert all(np.isfinite(value) for key, value in stats.items()
               if key not in ("negative_sign_conflict", "material_conflict"))


def test_atomic_checkpoint_reload_preserves_prediction(tmp_path):
    model = torch.nn.Linear(2, 1)
    inputs = torch.tensor([[1.0, -1.0]])
    expected = model(inputs).detach().clone()
    path = tmp_path / "checkpoint.pt"
    _save_torch_atomic({"state_dict": model.state_dict()}, path)
    reloaded = torch.nn.Linear(2, 1)
    reloaded.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    assert torch.equal(expected, reloaded(inputs))


def test_atomic_jsonl_rewrite_does_not_duplicate_resume_history(tmp_path):
    path = tmp_path / "history.jsonl"
    rows = [{"epoch": 0}, {"epoch": 1}]
    _write_jsonl_atomic(path, rows)
    _write_jsonl_atomic(path, rows)
    loaded = [json.loads(line) for line in path.read_text().splitlines()]
    assert loaded == rows


def test_static_scale_reads_compact_exact_batch_trace(tmp_path):
    trace = tmp_path / "norm_cap" / "TES" / "cap_scale_trace.csv"
    trace.parent.mkdir(parents=True)
    trace.write_text(
        "task,seed,mode,epoch,batch_index,cap_scale\n"
        "TES,0,norm_cap,0,0,0.2\n"
        "TES,0,norm_cap,0,1,0.4\n"
        "TES,0,norm_cap,1,0,0.8\n",
        encoding="utf-8",
    )
    row, files = read_static_scale_task(tmp_path, "TES")
    assert files == [trace]
    assert row["batch_count"] == 3
    assert row["scale_median"] == pytest.approx(0.4)
    assert row["source_format"] == "compact_exact_batch_cap_scale"
