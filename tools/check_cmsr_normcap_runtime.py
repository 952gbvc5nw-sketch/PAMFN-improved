#!/usr/bin/env python3
"""Dependency-free server self-check for the Norm-Cap smoke run."""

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
    norm_cap_scale,
    stage_c_uses_recovery,
)
from tools.derive_cmsr_static_scale import median_of_task_medians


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


def main():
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
    print("NORMCAP_RUNTIME_SELF_CHECK_PASS")


if __name__ == "__main__":
    main()
