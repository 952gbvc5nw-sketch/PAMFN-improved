#!/usr/bin/env python3
"""Dependency-free server self-check for the Norm-Cap smoke run."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline_cmsr_score_priority as score_priority
from pipeline_cmsr_score_priority import (
    _audit_loss_with_fixed_decoder,
    combine_shared_gradients,
    isolated_diagnostic_state,
    norm_cap_scale,
    stage_c_uses_recovery,
)
from tools.derive_cmsr_static_scale import median_of_task_medians
from utils.reproducibility import (
    restore_rng_state, rng_state, rng_states_equal, seed_all,
)


class _AuditSystem(nn.Module):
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


class _StatefulSystem(nn.Module):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args()
    scale = norm_cap_scale(2.0, 4.0)
    assert 0.0 < scale <= 1.0
    assert abs(scale - 0.25) < 1e-12
    combined, used, diagnostics = combine_shared_gradients(
        [torch.tensor([3.0, 4.0])],
        [torch.tensor([6.0, 8.0])],
        "static_matched", static_scale=0.25,
    )
    assert torch.equal(used[0], torch.tensor([1.5, 2.0]))
    assert torch.equal(combined[0], torch.tensor([4.5, 6.0]))
    assert diagnostics["effective_lambda"] == 0.025
    assert not stage_c_uses_recovery("base")
    assert not stage_c_uses_recovery("pretrain_only")
    assert stage_c_uses_recovery("static_matched")
    assert stage_c_uses_recovery("norm_cap")
    assert median_of_task_medians({
        "TES": 0.1, "PCS": 0.2, "Ball": 0.3,
        "Clubs": 0.4, "Hoop": 0.5, "Ribbon": 0.6,
    }) == 0.35
    system = _AuditSystem()
    decoder_state = {
        name: value.detach().clone()
        for name, value in system.recovery_heads.state_dict().items()
    }
    original_prepare = score_priority._prepare_pretrain_batch
    try:
        score_priority._prepare_pretrain_batch = (
            lambda batch, device: ({}, None, ["sample"], None)
        )
        audit_loss = _audit_loss_with_fixed_decoder(
            system, decoder_state, None, "Ball", 0
        )
    finally:
        score_priority._prepare_pretrain_batch = original_prepare
    assert audit_loss == 1.0
    assert system.pamfn.cmsr_diagnostics is False
    assert system.training is True
    assert system.target_embeddings.training is False
    seed_all(17)
    first_model = _StatefulSystem().train()
    second_model = _StatefulSystem().train()
    second_model.load_state_dict(first_model.state_dict())
    inputs = torch.tensor([
        [1.0, 2.0, 3.0], [3.0, 1.0, 2.0],
        [2.0, 3.0, 1.0], [1.5, 2.5, 3.5],
    ])
    initial_rng = rng_state()
    restore_rng_state(initial_rng)
    first_model(inputs)
    first_hidden, first_policy, _ = first_model(inputs + 0.25)
    first_rng = rng_state()
    restore_rng_state(initial_rng)
    second_model(inputs)
    with isolated_diagnostic_state(second_model, 991):
        _, _, recovery = second_model(inputs * 0.5)
        recovery_grads = torch.autograd.grad(
            recovery.square().mean(), second_model.parameters(),
            allow_unused=True,
        )
    second_hidden, second_policy, _ = second_model(inputs + 0.25)
    second_rng = rng_state()
    assert torch.equal(first_hidden, second_hidden)
    assert torch.equal(first_policy, second_policy)
    assert rng_states_equal(first_rng, second_rng)
    buffer_differences = [
        float(torch.max(torch.abs(a - b)).item())
        for a, b in zip(first_model.buffers(), second_model.buffers())
    ]
    assert max(buffer_differences, default=0.0) == 0.0
    recovery_gradient_norm = float(torch.sqrt(sum(
        torch.sum(value ** 2) for value in recovery_grads
        if value is not None
    )).item())
    assert recovery_gradient_norm > 0
    if args.output_dir:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "rng_noninterference_test.json").write_text(
            json.dumps({
                "passed": True,
                "batch2_hidden_max_abs_difference": float(torch.max(
                    torch.abs(first_hidden - second_hidden)
                ).item()),
                "batch2_policy_exact": bool(torch.equal(
                    first_policy, second_policy
                )),
                "global_rng_exact": bool(rng_states_equal(
                    first_rng, second_rng
                )),
            }, indent=2) + "\n", encoding="utf-8",
        )
        (output / "buffer_noninterference_test.json").write_text(
            json.dumps({
                "passed": True,
                "buffer_key_count": len(buffer_differences),
                "max_abs_difference": max(buffer_differences, default=0.0),
                "recovery_gradient_norm": recovery_gradient_norm,
            }, indent=2) + "\n", encoding="utf-8",
        )
    print("CMSR_RNG_BUFFER_NONINTERFERENCE_PASS")
    print("NORMCAP_RUNTIME_SELF_CHECK_PASS")


if __name__ == "__main__":
    main()
    # PyTorch 1.8.1 on the experiment server can hang during interpreter
    # teardown after this standalone check has already completed.  All files
    # above are written synchronously; flush the PASS markers and terminate
    # without entering the problematic library finalizers.  Assertion/errors
    # still take the normal non-zero path because this line is reached only
    # after main() returns successfully.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
