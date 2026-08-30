"""Analyze quality geometry on a fixed official-train audit crop."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import AQADataset  # noqa: E402
from main import build_configs, load_config  # noqa: E402
from models.ordinal_contrastive import (  # noqa: E402
    fixed_ordinal_margin_matrix,
    prototype_calibrated_margin_matrix,
)
from pipeline import build_model, setup_seed  # noqa: E402


def _arguments(task, mode, feature_dir):
    return SimpleNamespace(
        action=task, feats=2, multi_modality=True, modality="V",
        epochs=None, feat_dir=feature_dir,
        shared_rank_weight=0.0, shared_rank_margin=0.02,
        shared_rank_temperature=0.05, shared_list_weight=0.0,
        shared_list_margin=0.02, shared_list_temperature=0.05,
        ordinal_grade_weight=0.0, ordinal_prototype_weight=0.0001,
        ordinal_prototype_dim=128, ordinal_num_grades=4,
        ordinal_prototype_temperature=0.1,
        ordinal_prototype_order_margin=0.1,
        ordinal_prototype_order_scale=0.1,
        ordinal_contrastive_mode=mode,
    )


def _load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--max_pairs", type=int, default=10000)
    args = parser.parse_args()
    if args.gpu != "-1":
        __import__("os").environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.gpu != "-1"
        else "cpu"
    )
    run_args = _arguments(args.task, args.mode, args.feat_dir)
    config = load_config(args.task, 2)
    _, _, dataset_config, model_config, _, _ = build_configs(
        run_args, config
    )
    dataset = AQADataset(
        dataset_name=dataset_config["dataset_name"],
        feat_dir=dataset_config["feat_dir"],
        rgb_feat=dataset_config["rgb_feat"],
        flow_feat=dataset_config["flow_feat"],
        audio_feat=dataset_config["audio_feat"],
        squeeze_rgb_feat="mean",
        is_train=True,
        segments=-1,
        return_audit_metadata=True,
        audit_crop=True,
    )
    loader = DataLoader(
        dataset, batch_size=32, shuffle=False, num_workers=0
    )
    setup_seed(args.seed)
    model = build_model(**model_config)
    model.load_state_dict(_load_state(args.checkpoint))
    model.to(device).eval()
    embeddings = []
    labels = []
    sample_ids = []
    crop_trace = []
    with torch.no_grad():
        for video, audio, flow, label, metadata in loader:
            inputs = {
                "V": video.to(device),
                "A": audio.to(device),
                "F": flow.to(device),
            }
            _, information = model(inputs)
            embeddings.append(
                information["quality_embedding"].detach().cpu()
            )
            labels.append(label.float())
            sample_ids.extend(metadata["sample_id"])
            for index, sample_id in enumerate(metadata["sample_id"]):
                crop_trace.append({
                    "sample_id": str(sample_id),
                    "crop_start": int(metadata["crop_start"][index]),
                    "crop_stop": int(metadata["crop_stop"][index]),
                    "original_length": int(
                        metadata["original_length"][index]
                    ),
                })
    embedding = torch.cat(embeddings, dim=0).float()
    label = torch.cat(labels).float()
    grades = torch.bucketize(label, model.ordinal_thresholds.cpu())
    cosine = embedding @ embedding.t()
    count = cosine.shape[0]
    off_diagonal = ~torch.eye(count, dtype=torch.bool)
    dimension_std = embedding.std(dim=0, unbiased=False)

    upper = torch.triu_indices(count, count, offset=1)
    pair_count = upper.shape[1]
    rng = np.random.RandomState(args.seed)
    if pair_count > args.max_pairs:
        chosen = np.sort(rng.choice(
            pair_count, size=args.max_pairs, replace=False
        ))
        upper = upper[:, torch.from_numpy(chosen).long()]
    pair_gap = (
        grades[upper[0]] - grades[upper[1]]
    ).abs().numpy()
    pair_similarity = cosine[upper[0], upper[1]].numpy()
    pair_distance = 1.0 - pair_similarity
    relation = spearmanr(pair_gap, pair_distance).correlation
    if not np.isfinite(relation):
        relation = 0.0
    gap_similarity = {}
    for gap in (0, 1, 2, 3):
        values = pair_similarity[pair_gap == gap]
        gap_similarity[str(gap)] = (
            float(values.mean()) if values.size else None
        )

    max_margin = (
        (model.ordinal_num_grades - 1)
        * model.ordinal_prototype_order_margin
    )
    fixed = fixed_ordinal_margin_matrix(
        model.ordinal_num_grades,
        dtype=model.quality_prototypes.dtype,
        margin_per_grade=model.ordinal_prototype_order_margin,
    )
    margin, geometry = prototype_calibrated_margin_matrix(
        model.quality_prototypes.detach().cpu(),
        model.quality_axis.detach().cpu(),
        max_margin=max_margin,
        fallback_margin_per_grade=model.ordinal_prototype_order_margin,
    )
    d_margin = float(
        (margin - fixed).abs().mean() / max(max_margin, 1e-12)
    )
    result = {
        "task": args.task,
        "mode": args.mode,
        "audit_seed": args.seed,
        "audit_crop": "deterministic_center_crop_train_only",
        "sample_count": count,
        "sample_ids": sample_ids,
        "crop_trace": crop_trace,
        "embedding_mean_dimension_std": float(dimension_std.mean()),
        "embedding_min_dimension_std": float(dimension_std.min()),
        "mean_off_diagonal_cosine": float(cosine[off_diagonal].mean()),
        "grade_gap_distance_spearman": float(relation),
        "same_grade_mean_similarity": gap_similarity["0"],
        "gap1_mean_similarity": gap_similarity["1"],
        "gap2_mean_similarity": gap_similarity["2"],
        "gap3_mean_similarity": gap_similarity["3"],
        "pair_count": int(upper.shape[1]),
        "prototype_positions": [
            float(value) for value in geometry["positions"]
        ],
        "prototype_adjacent_gaps": [
            float(value) for value in geometry["gaps"]
        ],
        "prototype_margin_matrix": margin.tolist(),
        "fixed_margin_matrix": fixed.tolist(),
        "prototype_margin_fallback": bool(geometry["fallback"]),
        "d_margin": d_margin,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("PCOCR_CHECKPOINT_ANALYSIS_PASS")
    print(json.dumps({
        "task": args.task,
        "mode": args.mode,
        "embedding_std": result["embedding_mean_dimension_std"],
        "off_diagonal_cosine": result["mean_off_diagonal_cosine"],
        "grade_gap_spearman": result["grade_gap_distance_spearman"],
        "d_margin": d_margin,
    }))


if __name__ == "__main__":
    main()
