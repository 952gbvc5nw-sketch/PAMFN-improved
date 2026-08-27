#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.pamfn import CMFusion


def run_case(training, heads, kinds):
    torch.manual_seed(20260826 + heads * 10 + kinds)
    module = CMFusion(
        dim=8,
        kind_count=kinds,
        num_heads=heads,
        gap=True,
        dropout=0.1,
    )
    module.train(training)
    output, _, info = module(
        [torch.randn(2, 8, 7) for _ in range(3)],
        torch.randn(2, 8, 1),
        torch.randn(2, 8, 1),
        torch.tensor(10.0),
        return_temporal_contribution=True,
    )
    cross_error = float((
        info["cross_temporal"].mean(dim=2)
        - output.squeeze(2)
    ).abs().max().detach())
    raw_cross_error = float(
        info["raw_cross_reconstruction_max_error"].detach()
    )
    combined = torch.randn(2, 8, 1)
    single = torch.randn(2, 8, 1)
    temporal = torch.cat([
        combined.expand(-1, -1, 7),
        single.expand(-1, -1, 7),
        info["cross_temporal"],
    ], dim=1)
    global_source = torch.cat([combined, single, output], dim=1)
    source_error = float((
        temporal.mean(dim=2) - global_source.squeeze(2)
    ).abs().max().detach())
    projector = nn.Linear(24, 16)
    local = projector(temporal.transpose(1, 2))
    global_projected = projector(global_source.squeeze(2))
    projector_error = float((
        local.mean(dim=1) - global_projected
    ).abs().max().detach())
    return {
        "training": training,
        "heads": heads,
        "kinds": kinds,
        "cross_reconstruction_max_error": cross_error,
        "raw_cross_reconstruction_max_error": raw_cross_error,
        "source_reconstruction_max_error": source_error,
        "projector_reconstruction_max_error": projector_error,
        "finite": bool(
            torch.isfinite(temporal).all()
            and torch.isfinite(local).all()
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases = [
        run_case(training, heads, kinds)
        for training in (False, True)
        for heads in (1, 2)
        for kinds in (2, 4)
    ]
    passed = all(
        case["finite"]
        and case["cross_reconstruction_max_error"] <= 1e-5
        and case["source_reconstruction_max_error"] <= 1e-5
        and case["projector_reconstruction_max_error"] <= 1e-5
        for case in cases
    )
    result = {
        "decision": (
            "S3C_DECOMPOSITION_TEST_PASS"
            if passed else "S3C_DECOMPOSITION_TEST_FAIL"
        ),
        "passed": passed,
        "tolerance": 1e-5,
        "cases": cases,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(result["decision"])
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
