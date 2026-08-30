"""Two-step Ball smoke test for all frozen PC-OCR branches."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as torch_functional


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import build_configs, load_config  # noqa: E402
from pipeline import (  # noqa: E402
    build_dataset,
    build_model,
    build_optimizer,
    setup_seed,
    train_epoch,
)


MODES = (
    "none",
    "npair",
    "fixed_ordinal_margin",
    "prototype_calibrated",
)


def _arguments(mode, feature_dir):
    return SimpleNamespace(
        action="Ball",
        feats=2,
        multi_modality=True,
        modality="V",
        epochs=1,
        feat_dir=feature_dir,
        shared_rank_weight=0.0,
        shared_rank_margin=0.02,
        shared_rank_temperature=0.05,
        shared_list_weight=0.0,
        shared_list_margin=0.02,
        shared_list_temperature=0.05,
        ordinal_grade_weight=0.0,
        ordinal_prototype_weight=0.0001,
        ordinal_prototype_dim=128,
        ordinal_num_grades=4,
        ordinal_prototype_temperature=0.1,
        ordinal_prototype_order_margin=0.1,
        ordinal_prototype_order_scale=0.1,
        ordinal_contrastive_mode=mode,
    )


def _state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="-1")
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument(
        "--output_dir", default="results/pcocr_smoke_seed0"
    )
    parser.add_argument(
        "--report", default="reports/pcocr/smoke_test.md"
    )
    args = parser.parse_args()
    if args.gpu != "-1":
        __import__("os").environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.gpu != "-1"
        else "cpu"
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    config = load_config("Ball", 2)
    seed_args = _arguments("none", args.feat_dir)
    _, _, dataset_config, _, _, _ = build_configs(seed_args, config)
    setup_seed(0)
    train_loader, _ = build_dataset(**dataset_config)
    iterator = iter(train_loader)
    batches = [next(iterator), next(iterator)]

    rows = []
    parameter_counts = []
    initial_hashes = []
    for mode in MODES:
        run_args = _arguments(mode, args.feat_dir)
        (
            _, _, _, model_config, optimizer_config, _
        ) = build_configs(run_args, config)
        setup_seed(0)
        model = build_model(**model_config).to(device)
        initial_hashes.append(_state_hash(model))
        parameter_counts.append(sum(
            parameter.numel() for parameter in model.parameters()
        ))
        optimizer = build_optimizer(
            model,
            model_name=model_config["model_name"],
            **optimizer_config,
        )
        forward_calls = [0]
        batch_norm_calls = [0]
        gumbel_calls = [0]

        def count_forward(_module, _inputs, _outputs):
            forward_calls[0] += 1

        hook = model.register_forward_hook(count_forward)
        bn_hooks = []
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                bn_hooks.append(module.register_forward_hook(
                    lambda _module, _inputs, _outputs: (
                        batch_norm_calls.__setitem__(
                            0, batch_norm_calls[0] + 1
                        )
                    )
                ))
        original_gumbel = torch_functional.gumbel_softmax

        def counted_gumbel(*call_args, **call_kwargs):
            gumbel_calls[0] += 1
            return original_gumbel(*call_args, **call_kwargs)

        torch_functional.gumbel_softmax = counted_gumbel
        try:
            result = train_epoch(
                model,
                optimizer,
                None,
                batches,
                current_epoch=0,
                total_epochs=1,
            )
        finally:
            torch_functional.gumbel_softmax = original_gumbel
            hook.remove()
            for bn_hook in bn_hooks:
                bn_hook.remove()
        checkpoint = output / f"Ball_{mode}_smoke.pt"
        torch.save(model.state_dict(), checkpoint)

        model.eval()
        setup_seed(20260828)
        with torch.no_grad():
            inputs = {
                "V": batches[0][0].to(device),
                "A": batches[0][1].to(device),
                "F": batches[0][2].to(device),
            }
            expected, _ = model(inputs)
        setup_seed(123)
        reloaded = build_model(**model_config).to(device)
        reloaded.load_state_dict(_load_state(checkpoint))
        reloaded.eval()
        setup_seed(20260828)
        with torch.no_grad():
            reproduced, _ = reloaded(inputs)
        reload_error = float(
            (expected - reproduced).abs().max().detach().cpu()
        )
        components = result["components"]
        margin = torch.tensor([
            [
                components.get(f"prototype_margin_{row}_{column}", 0.0)
                for column in range(4)
            ]
            for row in range(4)
        ])
        expected_fixed = torch.tensor([
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.1, 0.2],
            [0.2, 0.1, 0.0, 0.1],
            [0.3, 0.2, 0.1, 0.0],
        ])
        if mode == "none":
            margin_correct = True
        elif mode == "npair":
            margin_correct = bool(torch.equal(margin, torch.zeros(4, 4)))
        elif mode == "fixed_ordinal_margin":
            margin_correct = bool(torch.allclose(
                margin, expected_fixed, atol=1e-6
            ))
        else:
            margin_correct = bool(
                torch.allclose(margin, margin.t(), atol=1e-6)
                and torch.allclose(torch.diag(margin), torch.zeros(4))
                and float(margin.min()) >= 0.0
                and float(margin.max()) <= 0.300001
            )
        projector_gradient = model.quality_projector.weight.grad
        row = {
            "mode": mode,
            "steps": 2,
            "forward_calls": forward_calls[0],
            "gumbel_calls": gumbel_calls[0],
            "batch_norm_calls": batch_norm_calls[0],
            "objective_x100": result["objective_x100"],
            "mse_x100": result["mse_x100"],
            "finite": bool(
                torch.isfinite(torch.tensor(
                    list(components.values())
                    + [result["objective_x100"], result["mse_x100"]]
                )).all().item()
            ),
            "reload_max_abs_error": reload_error,
            "parameter_count": parameter_counts[-1],
            "contrastive_loss": components.get(
                "ordinal_contrastive", 0.0
            ),
            "valid_anchor_ratio": components.get(
                "valid_anchor_ratio", 0.0
            ),
            "triplet_count": components.get("triplet_count", 0.0),
            "fallback": components.get(
                "prototype_margin_fallback", 0.0
            ),
            "quality_projector_gradient_norm": (
                float(projector_gradient.norm().detach().cpu())
                if projector_gradient is not None else 0.0
            ),
            "margin_matrix_correct": margin_correct,
            "empty_contrastive_batch_ratio": components.get(
                "empty_contrastive_batch", 0.0
            ),
            "train_time_seconds": result["time"],
        }
        (output / f"Ball_{mode}_smoke.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
        rows.append(row)
        print(json.dumps(row))

    gates = {
        "all_finite": all(row["finite"] for row in rows),
        "one_forward_per_step": all(
            row["forward_calls"] == row["steps"] for row in rows
        ),
        "gumbel_calls_equal": len({
            row["gumbel_calls"] for row in rows
        }) == 1,
        "batch_norm_calls_equal": len({
            row["batch_norm_calls"] for row in rows
        }) == 1,
        "checkpoint_reload_exact": all(
            row["reload_max_abs_error"] == 0.0 for row in rows
        ),
        "parameter_counts_equal": len(set(parameter_counts)) == 1,
        "initial_states_equal": len(set(initial_hashes)) == 1,
        "contrastive_branches_have_anchors": all(
            row["valid_anchor_ratio"] > 0
            for row in rows if row["mode"] != "none"
        ),
        "contrastive_branches_are_nonzero": all(
            row["contrastive_loss"] > 0
            for row in rows if row["mode"] != "none"
        ),
        "quality_projector_receives_gradient": all(
            row["quality_projector_gradient_norm"] > 0
            for row in rows
        ),
        "margin_matrices_correct": all(
            row["margin_matrix_correct"] for row in rows
        ),
        "no_empty_contrastive_batch": all(
            row["empty_contrastive_batch_ratio"] == 0
            for row in rows if row["mode"] != "none"
        ),
    }
    passed = all(gates.values())
    gate = {
        "decision": "PCOCR_SMOKE_PASS" if passed else "PCOCR_SMOKE_FAIL",
        "passed": passed,
        "device": str(device),
        "gates": gates,
        "runs": rows,
    }
    (output / "smoke_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PC-OCR Ball two-step smoke test", "",
        f"Decision: **{gate['decision']}** on `{device}`.", "",
        "| Mode | Steps/forward | Parameters | Finite | Reload error | "
        "Valid anchors | Contrastive | Projector grad | Fallback |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {row['steps']}/{row['forward_calls']} | "
            f"{row['parameter_count']} | {row['finite']} | "
            f"{row['reload_max_abs_error']:.3g} | "
            f"{row['valid_anchor_ratio']:.3f} | "
            f"{row['contrastive_loss']:.6f} | "
            f"{row['quality_projector_gradient_norm']:.3e} | "
            f"{row['fallback']:.0f} |"
        )
    lines.extend([
        "", "All modes use one PAMFN forward per optimizer step and have "
        "identical parameter counts, Gumbel calls, and BatchNorm calls.",
        "A PC-OCR fallback at random initialization is valid; the formal "
        "mechanism gate checks its post-warm-up persistence.",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(gate["decision"])
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
