#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import build_configs, load_config
from pipeline import (
    _prepare_batch,
    build_dataset,
    build_model,
    build_optimizer,
    setup_seed,
)


MODES = (
    "dense",
    "sparse",
    "ordered_sparse_unguided",
    "ordered_quality_sparse",
)


def experiment_args(mode, feat_dir):
    ordered = mode.startswith("ordered_")
    return SimpleNamespace(
        action="Ball",
        feats=2,
        multi_modality=True,
        modality="V",
        epochs=1,
        feat_dir=feat_dir,
        shared_rank_weight=0.0,
        shared_rank_margin=0.02,
        shared_rank_temperature=0.05,
        shared_list_weight=0.0,
        shared_list_margin=0.02,
        shared_list_temperature=0.05,
        ordinal_grade_weight=0.0,
        ordinal_prototype_weight=(1e-4 if ordered else 0.0),
        ordinal_prototype_dim=128,
        ordinal_num_grades=4,
        ordinal_prototype_temperature=0.1,
        ordinal_prototype_order_margin=0.1,
        ordinal_prototype_order_scale=0.1,
        temporal_cue_mode=mode,
    )


def tensor_hash(hasher, value):
    tensor = value.detach().cpu().contiguous()
    hasher.update(str(tensor.dtype).encode("utf-8"))
    hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
    hasher.update(tensor.numpy().tobytes())


def state_hash(model, include):
    hasher = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not include(name):
            continue
        hasher.update(name.encode("utf-8"))
        tensor_hash(hasher, value)
    return hasher.hexdigest()


def batch_hash(hasher, model_input, metadata):
    for name in ("V", "F", "A"):
        tensor_hash(hasher, model_input[name])
    for sample_id in metadata["sample_id"]:
        hasher.update(str(sample_id).encode("utf-8"))
    tensor_hash(hasher, metadata["valid_length"])
    tensor_hash(hasher, metadata["input_length"])


def scalar(value):
    return float(value.detach().cpu())


def run_mode(mode, feat_dir, output, device):
    setup_seed(0)
    args = experiment_args(mode, feat_dir)
    config = load_config("Ball", 2)
    (
        current,
        _,
        dataset_config,
        model_config,
        optimizer_config,
        _,
    ) = build_configs(args, config)
    train_loader, _ = build_dataset(**dataset_config)
    model = build_model(**model_config)
    core_hash = state_hash(
        model,
        lambda name: not (
            name.startswith("temporal_cue.")
            or name.startswith("quality_")
            or name == "ordinal_thresholds"
        ),
    )
    score_hash = state_hash(model, lambda name: name.startswith("fc."))
    cue_hash = state_hash(
        model, lambda name: name.startswith("temporal_cue.")
    )
    parameter_count = sum(p.numel() for p in model.parameters())
    cue_parameter_count = sum(
        p.numel() for p in model.temporal_cue.parameters()
    )
    optimizer = build_optimizer(
        model,
        model_name=model_config["model_name"],
        **optimizer_config,
    )
    model.to(device)
    model.set_temporal_cue_epoch(1, 10)
    model.train()

    trace = hashlib.sha256()
    residual_norms = []
    final_grad_norms = []
    content_grad_norms = []
    sparse_valid_zero = False
    padding_zero = True
    high_low_different = False
    q_min = 0.0
    q_max = 0.0
    first_batch = None
    for step, batch in enumerate(train_loader):
        if step == 2:
            break
        model_input, label, metadata = _prepare_batch(batch, device)
        batch_hash(trace, {
            name: value.detach().cpu()
            for name, value in model_input.items()
        }, {
            "sample_id": metadata["sample_id"],
            "valid_length": metadata["valid_length"].cpu(),
            "input_length": metadata["input_length"].cpu(),
        })
        if first_batch is None:
            first_batch = (
                {name: value.detach().cpu() for name, value in model_input.items()},
                {
                    "sample_id": list(metadata["sample_id"]),
                    "valid_length": metadata["valid_length"].cpu(),
                    "input_length": metadata["input_length"].cpu(),
                },
            )
        prediction, info = model(
            model_input, temporal_metadata=metadata
        )
        components = model.call_training_loss_components(
            prediction, label, **info
        )
        optimizer.zero_grad()
        components["objective"].backward()
        diagnostics = info["temporal_cue_diagnostics"]
        residual_norms.append(scalar(diagnostics["cue_residual_norm"]))
        final_grad_norms.append(float(
            model.temporal_cue.residual[-1].weight.grad.norm().cpu()
        ))
        high_grad = model.temporal_cue.high_content_head.weight.grad
        low_grad = model.temporal_cue.low_content_head.weight.grad
        content_grad_norms.append(float(
            0.0 if high_grad is None or low_grad is None
            else high_grad.norm().cpu() + low_grad.norm().cpu()
        ))
        high = diagnostics["high_weights"].detach()
        low = diagnostics["low_weights"].detach()
        valid_length = metadata["valid_length"].to(device)
        input_positions = torch.arange(
            model_input["V"].shape[1], device=device
        ).unsqueeze(0)
        stage_mask = model._stage2_valid_mask(
            input_positions < valid_length.unsqueeze(1)
        )
        mask = stage_mask
        padding_zero = padding_zero and bool(torch.all(
            high.masked_select(~mask) == 0
        ) and torch.all(low.masked_select(~mask) == 0))
        sparse_valid_zero = sparse_valid_zero or bool(torch.any(
            ((high == 0) | (low == 0)) & mask
        ))
        high_low_different = high_low_different or bool(
            torch.max(torch.abs(high - low)) > 1e-6
        )
        coordinate = diagnostics["quality_coordinate"].detach()
        q_min = min(q_min, scalar(coordinate.min()))
        q_max = max(q_max, scalar(coordinate.max()))
        if current["clip_grad"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()

    if len(residual_norms) != 2:
        raise RuntimeError("OQ_STCM_SMOKE_EXPECTED_TWO_STEPS")
    checkpoint = output / mode / "smoke_model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    cpu_input, cpu_metadata = first_batch
    eval_input = {name: value.to(device) for name, value in cpu_input.items()}
    eval_metadata = {
        "sample_id": cpu_metadata["sample_id"],
        "valid_length": cpu_metadata["valid_length"].to(device),
        "input_length": cpu_metadata["input_length"].to(device),
    }
    model.eval()
    torch.manual_seed(73)
    torch.cuda.manual_seed_all(73)
    with torch.no_grad():
        expected = model(
            eval_input, temporal_metadata=eval_metadata
        )[0].detach().cpu()
    model.cpu()
    del model
    torch.cuda.empty_cache()

    setup_seed(0)
    restored = build_model(**model_config)
    restored.load_state_dict(
        torch.load(checkpoint, map_location="cpu"), strict=True
    )
    restored.to(device).eval()
    torch.manual_seed(73)
    torch.cuda.manual_seed_all(73)
    with torch.no_grad():
        reproduced = restored(
            eval_input, temporal_metadata=eval_metadata
        )[0].detach().cpu()
    reload_equal = bool(torch.equal(expected, reproduced))
    del restored
    torch.cuda.empty_cache()

    result = {
        "mode": mode,
        "steps": 2,
        "core_hash": core_hash,
        "score_head_hash": score_hash,
        "cue_hash": cue_hash,
        "train_trace_hash": trace.hexdigest(),
        "parameter_count": parameter_count,
        "cue_parameter_count": cue_parameter_count,
        "initial_residual_zero": residual_norms[0] == 0.0,
        "residual_nonzero_after_step": residual_norms[1] > 0.0,
        "final_layer_gradient_nonzero": max(final_grad_norms) > 0.0,
        "content_head_gradient_nonzero": content_grad_norms[1] > 0.0,
        "padding_weights_zero": padding_zero,
        "sparse_valid_zero": (
            True if mode == "dense" else sparse_valid_zero
        ),
        "high_low_weights_different": high_low_different,
        "quality_coordinate_min": q_min,
        "quality_coordinate_max": q_max,
        "checkpoint_reload_equal": reload_equal,
        "finite": all(bool(
            torch.isfinite(torch.tensor(values)).all()
        ) for values in (
            residual_norms, final_grad_norms, content_grad_norms
        )),
    }
    result["passed"] = all([
        result["initial_residual_zero"],
        result["residual_nonzero_after_step"],
        result["final_layer_gradient_nonzero"],
        result["content_head_gradient_nonzero"],
        result["padding_weights_zero"],
        result["sparse_valid_zero"],
        result["high_low_weights_different"],
        result["quality_coordinate_min"] >= -1.0,
        result["quality_coordinate_max"] <= 1.0,
        result["checkpoint_reload_equal"],
        result["finite"],
    ])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--report_dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    report = Path(args.report_dir)
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("OQ-STCM real-data smoke requires CUDA")
    device = torch.device("cuda")
    results = []
    for mode in MODES:
        print(f"OQ-STCM smoke: mode={mode}", flush=True)
        result = run_mode(mode, args.feat_dir, output, device)
        results.append(result)
        print(
            f"  passed={result['passed']} "
            f"residual={result['residual_nonzero_after_step']} "
            f"reload={result['checkpoint_reload_equal']}",
            flush=True,
        )

    fairness = {
        "core_hash_equal": len({r["core_hash"] for r in results}) == 1,
        "score_head_hash_equal": len({
            r["score_head_hash"] for r in results
        }) == 1,
        "base_cue_train_trace_equal": (
            results[0]["train_trace_hash"]
            == results[1]["train_trace_hash"]
        ),
        "ordered_cue_train_trace_equal": (
            results[2]["train_trace_hash"]
            == results[3]["train_trace_hash"]
        ),
        "cue_hash_equal": len({r["cue_hash"] for r in results}) == 1,
        "cue_parameter_count_equal": len({
            r["cue_parameter_count"] for r in results
        }) == 1,
    }
    passed = all(r["passed"] for r in results) and all(fairness.values())
    gate = {
        "decision": (
            "OQ_STCM_CUE_SMOKE_PASS"
            if passed else "OQ_STCM_CUE_SMOKE_FAIL"
        ),
        "passed": passed,
        "modes": results,
        "fairness": fairness,
    }
    (report / "cue_smoke_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# OQ-STCM Cue Smoke",
        "",
        f"```text\n{gate['decision']}\n```",
        "",
        "| Mode | Passed | Cue params | Residual | Reload |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['mode']} | {row['passed']} | "
            f"{row['cue_parameter_count']} | "
            f"{row['residual_nonzero_after_step']} | "
            f"{row['checkpoint_reload_equal']} |"
        )
    (report / "smoke_test.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(gate["decision"])
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
