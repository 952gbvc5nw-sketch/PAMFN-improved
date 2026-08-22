#!/usr/bin/env python
import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from datasets import get_train_quality_thresholds
from pipeline import (
    _load_state_dict,
    _prepare_batch,
    _spearman,
    build_dataset,
    build_model,
    setup_seed,
)


ACTIONS = ("TES", "PCS", "Ball")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export test-set ordered-quality uncertainty diagnostics"
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--action", required=True, choices=ACTIONS)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feat-dir", default="./data/features")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _configs(action, feat_dir):
    if action in ("TES", "PCS"):
        import configs.FISV_feats2 as config
    else:
        import configs.RG_feats2 as config
    current = config.multi_modality
    thresholds = get_train_quality_thresholds(action, 4)
    dataset_config = {
        "dataset_name": action,
        "feat_dir": feat_dir,
        "rgb_feat": config.features["V"],
        "flow_feat": config.features["F"],
        "audio_feat": config.features["A"],
        "batch_size": current["batch_size"],
        "num_workers": current["num_workers"],
    }
    model_config = {
        "model_name": "pamfn_final",
        "model_conf": {
            "model_dim": current["model_dim"],
            "fc_drop": current["fc_drop"],
            "fc_r": current["fc_r"],
            "feat_drop": current["feat_drop"],
            "K": current["K"],
            "ms_heads": current["ms_heads"],
            "cm_heads": current["cm_heads"],
            "ckpt_dir": current["ckpt_dir"],
            "rgb_ckpt_name": current["rgb_ckpt_name"],
            "flow_ckpt_name": current["flow_ckpt_name"],
            "audio_ckpt_name": current["audio_ckpt_name"],
            "dataset_name": action,
            "ordinal_prototype_weight": 1e-4,
            "ordinal_quality_thresholds": thresholds,
            "ordinal_num_grades": 4,
            "ordinal_prototype_dim": 128,
            "ordinal_prototype_temperature": 0.1,
            "ordinal_prototype_order_margin": 0.1,
            "ordinal_prototype_order_scale": 0.1,
        },
    }
    return dataset_config, model_config, thresholds


def uncertainty_statistics(embedding, prototypes, temperature):
    prototypes = F.normalize(prototypes, dim=1)
    logits = embedding @ prototypes.transpose(0, 1) / temperature
    probabilities = F.softmax(logits, dim=1)
    entropy = -(
        probabilities * torch.log(probabilities.clamp_min(1e-12))
    ).sum(dim=1) / math.log(probabilities.shape[1])
    top_two = torch.topk(probabilities, k=2, dim=1)[0]
    return {
        "probabilities": probabilities,
        "normalized_entropy": entropy,
        "max_probability": top_two[:, 0],
        "prototype_margin": top_two[:, 0] - top_two[:, 1],
        "predicted_grade": probabilities.argmax(dim=1),
    }


def boundary_statistics(labels, thresholds):
    threshold_tensor = torch.as_tensor(
        thresholds, dtype=labels.dtype, device=labels.device
    )
    grades = torch.bucketize(labels, threshold_tensor)
    distances = torch.abs(
        labels.unsqueeze(1) - threshold_tensor.unsqueeze(0)
    )
    nearest = distances.min(dim=1)[0]
    edges = torch.cat((
        labels.new_tensor([0.0]),
        threshold_tensor,
        labels.new_tensor([1.0]),
    ))
    widths = edges[grades + 1] - edges[grades]
    normalized = nearest / widths.clamp_min(1e-12)
    return grades, nearest, normalized


def export(args):
    if args.gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    setup_seed(args.seed)
    dataset_config, model_config, thresholds = _configs(
        args.action, args.feat_dir
    )
    _, test_loader = build_dataset(**dataset_config)
    model = build_model(**model_config)
    model.load_state_dict(_load_state_dict(args.checkpoint))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    sample_ids = [sample_id for sample_id, _ in test_loader.dataset.labels]
    rows = []
    predictions = []
    labels_all = []
    with torch.no_grad():
        for index, batch in enumerate(test_loader):
            model_input, label = _prepare_batch(batch, device)
            prediction, info = model(model_input)
            embedding = info.get("quality_embedding")
            if embedding is None:
                raise RuntimeError("checkpoint did not produce quality_embedding")
            uncertainty = uncertainty_statistics(
                embedding,
                model.quality_prototypes,
                model.ordinal_prototype_temperature,
            )
            true_grade, boundary_distance, normalized_boundary = (
                boundary_statistics(label.reshape(-1), thresholds)
            )
            probability = uncertainty["probabilities"][0]
            prediction_value = float(prediction.reshape(-1)[0].item())
            label_value = float(label.reshape(-1)[0].item())
            row = {
                "sample_id": sample_ids[index],
                "action": args.action,
                "label": label_value,
                "prediction": prediction_value,
                "absolute_error": abs(prediction_value - label_value),
                "normalized_entropy": float(
                    uncertainty["normalized_entropy"][0].item()
                ),
                "max_probability": float(
                    uncertainty["max_probability"][0].item()
                ),
                "prototype_margin": float(
                    uncertainty["prototype_margin"][0].item()
                ),
                "boundary_distance": float(boundary_distance[0].item()),
                "normalized_boundary_distance": float(
                    normalized_boundary[0].item()
                ),
                "true_grade": int(true_grade[0].item()),
                "predicted_grade": int(
                    uncertainty["predicted_grade"][0].item()
                ),
            }
            for grade, value in enumerate(probability):
                row[f"grade_probability_{grade}"] = float(value.item())
            rows.append(row)
            predictions.append(prediction_value)
            labels_all.append(label_value)

    if len(rows) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("invalid sample IDs in uncertainty export")
    output_parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_parent, exist_ok=True)
    temporary = args.output + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, args.output)
    metrics = {
        "action": args.action,
        "samples": len(rows),
        "coef": _spearman(predictions, labels_all) * 100.0,
        "mse": float(np.mean(
            (np.asarray(predictions) - np.asarray(labels_all)) ** 2
        )),
        "checkpoint": os.path.abspath(args.checkpoint),
        "output": os.path.abspath(args.output),
        "thresholds": thresholds,
    }
    manifest = os.path.splitext(args.output)[0] + "_manifest.json"
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main():
    export(parse_args())


if __name__ == "__main__":
    main()
