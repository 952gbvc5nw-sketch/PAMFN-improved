import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from datasets import AQADataset, read_labels
from models.reference_delta_scorer import (
    DELTA_MODES,
    ReferenceDeltaScorer,
    pool_reference_features,
)
from pipeline import (
    _prepare_batch,
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
)
from utils.reproducibility import (
    canonical_hash,
    file_sha256,
    isolated_rng,
    restore_rng_state,
    rng_state,
    stable_seed,
    state_dict_sha256,
)


REFERENCE_PERCENTILES = (0.2, 0.5, 0.8)


def _git_snapshot():
    def run(*arguments):
        return subprocess.check_output(
            ("git",) + arguments, stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    try:
        commit = run("rev-parse", "HEAD")
        branch = run("branch", "--show-current")
        diff_stat = run("diff", "--stat")
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "REFERENCE_DELTA_GIT_COMMIT_UNAVAILABLE"
        ) from error
    if not commit:
        raise RuntimeError("REFERENCE_DELTA_GIT_COMMIT_UNAVAILABLE")
    return {"branch": branch, "git_commit": commit, "git_diff_stat": diff_stat}


def deterministic_derangement(size, *seed_parts):
    if size < 2:
        raise ValueError("REFERENCE_BATCH_TOO_SMALL")
    order = np.random.RandomState(
        stable_seed(*seed_parts)
    ).permutation(size)
    references = np.empty(size, dtype=np.int64)
    references[order] = np.roll(order, 1)
    if np.any(references == np.arange(size)):
        raise AssertionError("derangement produced a self-pair")
    return references


def pair_distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("pair distribution is empty")
    quantiles = np.quantile(values, (0.1, 0.25, 0.5, 0.75, 0.9))
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "q10": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "q50": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "q90": float(quantiles[4]),
        "fraction_abs_lt_0p02": float(np.mean(np.abs(values) < 0.02)),
        "fraction_abs_gt_0p2": float(np.mean(np.abs(values) > 0.2)),
    }


def aggregate_reference_predictions(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("multi-reference inference requires three values")
    raw_average = float(values.mean())
    return float(np.clip(raw_average, 0.0, 1.0)), raw_average


def _label_path(task, train=True):
    directory = "RG" if task in ("Ball", "Clubs", "Hoop", "Ribbon") else "FISV"
    return os.path.join("data", directory, "train.txt" if train else "test.txt")


def _feature_fingerprints(dataset_config):
    task = dataset_config["dataset_name"]
    feature_task = "FISV" if task in ("TES", "PCS") else task
    result = {}
    for stream, key in (
            ("rgb", "rgb_feat"),
            ("flow", "flow_feat"),
            ("audio", "audio_feat")):
        path = os.path.join(
            dataset_config["feat_dir"],
            "{}_{}_{}.npy".format(
                feature_task, stream, dataset_config[key]
            ),
        )
        stat = os.stat(path)
        result[stream] = {
            "path": os.path.abspath(path),
            "size": int(stat.st_size),
            "mtime_ns": int(
                getattr(stat, "st_mtime_ns", stat.st_mtime * 1e9)
            ),
        }
    return result


def select_reference_bank(task, seed):
    rows = read_labels(task, True)
    scores = np.asarray([score for _, score in rows], dtype=np.float64)
    targets = np.quantile(scores, REFERENCE_PERCENTILES)
    available = list(rows)
    selected = []
    for percentile, target in zip(REFERENCE_PERCENTILES, targets):
        candidates = sorted(
            available,
            key=lambda row: (abs(row[1] - target), str(row[0])),
        )
        sample_id, score = candidates[0]
        available.remove(candidates[0])
        scale = 45.0 if task in ("TES", "PCS") else 25.0
        selected.append({
            "video_id": sample_id,
            "normalized_score": float(score),
            "raw_score": float(score * scale),
            "score_percentile": float(percentile),
        })
    return {
        "task": task,
        "seed": int(seed),
        "references": selected,
        "label_file_hash": file_sha256(_label_path(task, True)),
        "selection_rule": (
            "nearest unique train score to numpy quantiles 0.2/0.5/0.8; "
            "ties by lexicographic video ID"
        ),
    }


def load_or_create_reference_bank(task, seed, root="reference_banks"):
    expected = select_reference_bank(task, seed)
    path = Path(root) / task / ("seed_{}.json".format(seed))
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != expected:
            raise ValueError("existing reference bank does not match frozen rule")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(expected, indent=2) + "\n", encoding="utf-8"
        )
    return expected, str(path)


def _build_datasets(dataset_config):
    kwargs = dict(dataset_config)
    batch_size = kwargs.pop("batch_size", 32)
    num_workers = kwargs.pop("num_workers", 2)
    kwargs.pop("return_rubric_labels", None)
    kwargs.pop("return_valid_mask", None)
    kwargs.pop("return_crop_metadata", None)
    train_dataset = AQADataset(
        **kwargs,
        squeeze_rgb_feat="mean",
        is_train=True,
        sequence_sampling="legacy",
        return_valid_mask=True,
        return_crop_metadata=True,
    )
    test_dataset = AQADataset(
        **kwargs,
        squeeze_rgb_feat="mean",
        is_train=False,
        sequence_sampling="legacy",
        return_valid_mask=True,
        return_crop_metadata=True,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        pin_memory=False, num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        pin_memory=False, num_workers=num_workers,
    )
    return train_loader, test_loader


def _build_reference_loader(dataset_config, reference_bank):
    kwargs = dict(dataset_config)
    kwargs.pop("batch_size", None)
    num_workers = kwargs.pop("num_workers", 2)
    kwargs.pop("return_rubric_labels", None)
    kwargs.pop("return_valid_mask", None)
    kwargs.pop("return_crop_metadata", None)
    dataset = AQADataset(
        **kwargs,
        squeeze_rgb_feat="mean",
        is_train=False,
        label_split="train",
        sample_ids=[
            row["video_id"] for row in reference_bank["references"]
        ],
        sequence_sampling="legacy",
        return_valid_mask=True,
        return_crop_metadata=True,
    )
    return DataLoader(
        dataset, batch_size=1, shuffle=False,
        pin_memory=False, num_workers=num_workers,
    )


class ReferenceDeltaSystem(nn.Module):
    def __init__(self, pamfn, scorer):
        super().__init__()
        self.pamfn = pamfn
        self.scorer = scorer
        self.pamfn.reference_delta_diagnostics = True

    def pooled_features(self, model_input):
        _, information = self.pamfn(model_input)
        return pool_reference_features(
            information["reference_delta_features"]
        )


def _metadata_lists(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("reference pipeline requires crop metadata")
    sample_ids = [str(value) for value in metadata["sample_id"]]
    starts = metadata["crop_start"]
    if torch.is_tensor(starts):
        starts = starts.detach().cpu().tolist()
    return sample_ids, [int(value) for value in starts]


def _index_features(features, indices):
    return {
        stream: tuple(value[indices] for value in stages)
        for stream, stages in features.items()
    }


def _single_features(features, index):
    return {
        stream: tuple(value[index:index + 1] for value in stages)
        for stream, stages in features.items()
    }


def _append_batch(model_input, label, metadata, extra_batch, device):
    extra_input, extra_label, extra_metadata = _prepare_batch(
        extra_batch, device, return_metadata=True
    )
    combined_input = {
        key: torch.cat([model_input[key], extra_input[key]], dim=0)
        for key in model_input
    }
    combined_label = torch.cat([label, extra_label], dim=0)
    combined_metadata = {}
    for key in metadata:
        first = metadata[key]
        second = extra_metadata[key]
        if torch.is_tensor(first):
            combined_metadata[key] = torch.cat([first, second], dim=0)
        else:
            combined_metadata[key] = list(first) + list(second)
    return combined_input, combined_label, combined_metadata


def _fixed_reference_batch(dataset, task, seed):
    index = min(
        range(len(dataset)),
        key=lambda value: str(dataset.labels[value][0]),
    )
    with isolated_rng(stable_seed(task, seed, "reference_buffer")):
        sample = dataset[index]
    return default_collate([sample])


def _metric_result(predictions, labels):
    predictions = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    residual = predictions - labels
    coefficient = spearmanr(predictions, labels)[0]
    prediction_std = float(predictions.std())
    ground_truth_std = float(labels.std())
    ratio = prediction_std / ground_truth_std if ground_truth_std else math.inf
    return {
        "srcc": float(coefficient),
        "coef": float(coefficient * 100),
        "mse": float(np.mean(residual ** 2)),
        "mae": float(np.mean(np.abs(residual))),
        "signed_bias": float(np.mean(residual)),
        "prediction_std": prediction_std,
        "ground_truth_std": ground_truth_std,
        "std_ratio": float(ratio),
        "score_collapse": bool(ratio < 0.1),
    }


def _extract_absolute(model, model_input):
    prediction, information = model(model_input)
    return prediction.reshape(-1), information


def train_reference_epoch(
        model, optimizer, scheduler, loader, task, seed, epoch,
        score_mode, reference_buffer, max_optimizer_steps=None):
    model.train()
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    device = next(model.parameters()).device
    order_hash = hashlib.sha256()
    crop_hash = hashlib.sha256()
    pair_hash = hashlib.sha256()
    target_deltas = []
    predictions = []
    labels = []
    objectives = []
    stage_losses = []
    stage_gradients = []
    optimizer_steps = 0
    started = time.time()
    for batch_index, batch in enumerate(loader):
        if max_optimizer_steps is not None and optimizer_steps >= max_optimizer_steps:
            break
        model_input, label, metadata = _prepare_batch(
            batch, device, return_metadata=True
        )
        original_batch_size = int(label.shape[0])
        used_buffer = original_batch_size < 2
        if used_buffer:
            model_input, label, metadata = _append_batch(
                model_input, label, metadata, reference_buffer, device
            )
        sample_ids, crop_starts = _metadata_lists(metadata)
        query_ids = sample_ids[:original_batch_size]
        order_hash.update("\n".join(query_ids).encode("utf-8"))
        crop_hash.update("\n".join(
            "{}:{}".format(sample, start)
            for sample, start in zip(
                query_ids, crop_starts[:original_batch_size]
            )
        ).encode("utf-8"))

        if score_mode == "absolute":
            prediction, information = _extract_absolute(model, model_input)
            prediction = prediction[:original_batch_size]
            objective = model.call_loss(
                prediction, label[:original_batch_size], **information
            )
            stage_loss_values = ()
            scheduled = deterministic_derangement(
                max(original_batch_size, 2), task, seed, epoch, batch_index
            )[:original_batch_size]
            reference_ids = [
                sample_ids[int(value)] for value in scheduled
            ]
        else:
            features = model.pooled_features(model_input)
            if used_buffer:
                query_index = torch.tensor([0], device=device)
                reference_index = torch.tensor([1], device=device)
            else:
                references = deterministic_derangement(
                    original_batch_size, task, seed, epoch, batch_index
                )
                query_index = torch.arange(original_batch_size, device=device)
                reference_index = torch.as_tensor(
                    references, device=device, dtype=torch.long
                )
            query = _index_features(features, query_index)
            reference = _index_features(features, reference_index)
            with isolated_rng(stable_seed(
                    task, seed, epoch, batch_index, "delta_dropout")):
                result = model.scorer(query, reference)
            target = label[query_index] - label[reference_index]
            losses = model.scorer.loss(result, target)
            objective = losses["objective"]
            stage_loss_values = losses["stage_losses"]
            prediction = torch.clamp(
                label[reference_index] + result["delta"], 0.0, 1.0
            )
            target_deltas.extend(target.detach().cpu().tolist())
            reference_ids = [sample_ids[int(value)] for value in reference_index]

        pair_hash.update("\n".join(
            "{}->{}".format(query, reference)
            for query, reference in zip(query_ids, reference_ids)
        ).encode("utf-8"))
        optimizer.zero_grad()
        objective.backward()
        if score_mode != "absolute":
            gradients = []
            for comparator in model.scorer.comparators:
                values = [
                    parameter.grad.detach()
                    for parameter in comparator.parameters()
                    if parameter.grad is not None
                ]
                gradients.append(float(torch.sqrt(sum(
                    torch.sum(value ** 2) for value in values
                )).cpu()) if values else 0.0)
            stage_gradients.append(gradients)
        optimizer.step()
        optimizer_steps += 1
        objectives.append(float(objective.detach().cpu()))
        if stage_loss_values:
            stage_losses.append([
                float(value.detach().cpu()) for value in stage_loss_values
            ])
        predictions.extend(prediction.detach().cpu().tolist())
        labels.extend(label[:original_batch_size].detach().cpu().tolist())

    if scheduler is not None:
        scheduler.step(epoch + 1)
    result = _metric_result(predictions, labels)
    result.update({
        "objective": float(np.mean(objectives)),
        "optimizer_steps": optimizer_steps,
        "time": time.time() - started,
        "sample_order_hash": order_hash.hexdigest(),
        "crop_trace_hash": crop_hash.hexdigest(),
        "pair_trace_hash": pair_hash.hexdigest(),
        "pair_distribution": (
            pair_distribution(target_deltas)
            if target_deltas else None
        ),
        "stage_losses": (
            np.mean(stage_losses, axis=0).tolist()
            if stage_losses else []
        ),
        "stage_gradient_norms": (
            np.mean(stage_gradients, axis=0).tolist()
            if stage_gradients else []
        ),
    })
    return result


def _cache_references(model, loader, task, seed, epoch):
    cached = []
    device = next(model.parameters()).device
    with isolated_rng(stable_seed(task, seed, epoch, "reference_cache")):
        with torch.no_grad():
            for batch in loader:
                model_input, label, metadata = _prepare_batch(
                    batch, device, return_metadata=True
                )
                sample_ids, _ = _metadata_lists(metadata)
                cached.append({
                    "video_id": sample_ids[0],
                    "score": float(label.item()),
                    "features": model.pooled_features(model_input),
                })
    return cached


def evaluate_reference_model(
        model, test_loader, reference_loader, task, seed, epoch,
        score_mode, forced_query_rng=None):
    model.eval()
    device = next(model.parameters()).device
    cache_started = time.time()
    references = (
        _cache_references(model, reference_loader, task, seed, epoch)
        if score_mode != "absolute" else []
    )
    cache_time = time.time() - cache_started
    if forced_query_rng is not None:
        restore_rng_state(forced_query_rng)
    query_rng = rng_state()
    predictions = []
    labels = []
    identifiers = []
    reference_rows = []
    clipping_count = 0
    inference_started = time.time()
    with torch.no_grad():
        for batch in test_loader:
            model_input, label, metadata = _prepare_batch(
                batch, device, return_metadata=True
            )
            sample_ids, _ = _metadata_lists(metadata)
            if score_mode == "absolute":
                prediction, _ = _extract_absolute(model, model_input)
                final = float(prediction.item())
            else:
                query = model.pooled_features(model_input)
                per_reference = []
                for reference in references:
                    result = model.scorer(query, reference["features"])
                    raw = reference["score"] + float(result["delta"].item())
                    per_reference.append(raw)
                final, raw_average = aggregate_reference_predictions(
                    per_reference
                )
                clipping_count += int(final != raw_average)
                reference_rows.append({
                    "sample_id": sample_ids[0],
                    "reference_predictions": per_reference,
                    "reference_prediction_std": float(np.std(per_reference)),
                    "reference_prediction_range": float(
                        np.max(per_reference) - np.min(per_reference)
                    ),
                    "out_of_range_before_clipping": bool(
                        raw_average < 0 or raw_average > 1
                    ),
                    "final_prediction": final,
                })
            identifiers.append(sample_ids[0])
            predictions.append(final)
            labels.append(float(label.item()))
    metrics = _metric_result(predictions, labels)
    metrics.update({
        "clipping_rate": float(clipping_count / max(len(labels), 1)),
        "sample_ids": identifiers,
        "predictions": predictions,
        "labels": labels,
        "reference_rows": reference_rows,
        "query_rng_state": query_rng,
        "test_inference_time_seconds": time.time() - inference_started,
        "reference_cache_time_seconds": cache_time,
    })
    return metrics


def _save_checkpoint(path, model, optimizer, scheduler, payload):
    value = dict(payload)
    value.update({
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": rng_state(),
    })
    torch.save(value, path)


def _load_checkpoint_cpu(path):
    """Load a checkpoint without moving its saved CPU RNG state to CUDA."""
    try:
        # PyTorch 2.6+ defaults to weights_only=True, but this trusted local
        # checkpoint also stores optimizer, metrics, and RNG states.
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # PyTorch 1.8.1 on the experiment server has no weights_only argument.
        return torch.load(path, map_location="cpu")


def _write_predictions(path, result):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "label", "prediction"))
        writer.writerows(zip(
            result["sample_ids"], result["labels"], result["predictions"]
        ))


def _json_safe_metrics(result):
    return {
        key: value for key, value in result.items()
        if key not in (
            "sample_ids", "predictions", "labels", "reference_rows",
            "query_rng_state",
        )
    }


def go_reference_delta(
        model_config, optimizer_config, scheduler_config,
        dataset_config, epoch_num, score_mode, output_dir,
        seed=0, max_optimizer_steps_per_epoch=None, log_func=None,
        reference_bank_root="reference_banks"):
    if score_mode not in ("absolute",) + DELTA_MODES:
        raise ValueError("unknown score mode: " + score_mode)
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    git_snapshot = _git_snapshot()
    train_loader, test_loader = _build_datasets(dataset_config)
    reference_bank, reference_bank_path = load_or_create_reference_bank(
        dataset_config["dataset_name"], seed, reference_bank_root
    )
    reference_loader = _build_reference_loader(
        dataset_config, reference_bank
    )
    pamfn = build_model(**model_config)
    initial_pamfn_hash = state_dict_sha256(pamfn.state_dict())
    if score_mode == "absolute":
        model = pamfn
        auxiliary_parameters = 0
    else:
        post_pamfn_rng = rng_state()
        scorer = ReferenceDeltaScorer(
            score_mode=score_mode,
            model_dim=model_config["model_conf"]["model_dim"],
            dropout=model_config["model_conf"]["fc_drop"],
        )
        restore_rng_state(post_pamfn_rng)
        model = ReferenceDeltaSystem(pamfn, scorer)
        auxiliary_parameters = sum(
            parameter.numel() for parameter in scorer.parameters()
        )
    optimizer = build_optimizer(
        model, model_name=(
            "pamfn_final" if score_mode == "absolute" else "reference_delta"
        ), **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    reference_buffer = _fixed_reference_batch(
        train_loader.dataset, dataset_config["dataset_name"], seed
    )
    config_payload = {
        "model_config": model_config,
        "optimizer_config": optimizer_config,
        "scheduler_config": scheduler_config,
        "dataset_config": dataset_config,
        "epoch_num": int(epoch_num),
        "score_mode": score_mode,
        "seed": int(seed),
        "reference_bank": reference_bank,
    }
    trace = {
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "score_mode": score_mode,
        **git_snapshot,
        "initial_pamfn_hash": initial_pamfn_hash,
        "config_hash": canonical_hash(config_payload),
        "dataset_hash": canonical_hash({
            "train": file_sha256(_label_path(dataset_config["dataset_name"], True)),
            "test": file_sha256(_label_path(dataset_config["dataset_name"], False)),
            "features": _feature_fingerprints(dataset_config),
        }),
        "reference_bank_hash": canonical_hash(reference_bank),
        "reference_bank_path": reference_bank_path,
        "optimizer_hash": canonical_hash(optimizer_config),
        "scheduler_hash": canonical_hash(scheduler_config),
        "modality_checkpoint_hashes": {
            modality: file_sha256(os.path.join(
                model_config["model_conf"]["ckpt_dir"],
                "{}_{}_{}.pth".format(
                    dataset_config["dataset_name"], modality,
                    model_config["model_conf"][name],
                ),
            ))
            for modality, name in (
                ("rgb", "rgb_ckpt_name"),
                ("flow", "flow_ckpt_name"),
                ("audio", "audio_ckpt_name"),
            )
        },
        "auxiliary_parameter_count": auxiliary_parameters,
        "epochs": [],
    }
    (output / "run_config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )
    (output / "fairness_trace.json").write_text(
        json.dumps(trace, indent=2) + "\n", encoding="utf-8"
    )
    max_coef = 0.0
    max_avg_coef = 0.0
    min_loss = 10.0
    min_avg_loss = 10.0
    test_coefs = []
    test_losses = []
    best_result = None
    best_epoch = -1
    peak_memory = 0
    epoch_train_times = []
    history_path = output / "legacy_history.jsonl"
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(epoch_num):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            train_result = train_reference_epoch(
                model, optimizer, scheduler, train_loader,
                dataset_config["dataset_name"], seed, epoch,
                score_mode, reference_buffer,
                max_optimizer_steps=max_optimizer_steps_per_epoch,
            )
            evaluation = evaluate_reference_model(
                model, test_loader, reference_loader,
                dataset_config["dataset_name"], seed, epoch, score_mode,
            )
            if torch.cuda.is_available():
                peak_memory = max(
                    peak_memory,
                    int(torch.cuda.max_memory_allocated(device)),
                )
            test_coefs.append(evaluation["coef"])
            test_losses.append(evaluation["mse"] * 100)
            epoch_train_times.append(train_result["time"])
            average_coef = float(np.mean(test_coefs[-10:]))
            average_loss = float(np.mean(test_losses[-10:]))
            row = {
                "epoch": epoch,
                "train": train_result,
                "test": _json_safe_metrics(evaluation),
                "average_coef": average_coef,
                "average_loss_x100": average_loss,
            }
            history.write(json.dumps(row) + "\n")
            history.flush()
            trace["epochs"].append({
                "epoch": epoch,
                "sample_order_hash": train_result["sample_order_hash"],
                "crop_trace_hash": train_result["crop_trace_hash"],
                "pair_trace_hash": train_result["pair_trace_hash"],
            })
            (output / "fairness_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n", encoding="utf-8"
            )
            if evaluation["coef"] > max_coef:
                max_coef = evaluation["coef"]
                best_epoch = epoch
                best_result = evaluation
                _save_checkpoint(
                    output / "best_coef.pt", model, optimizer, scheduler,
                    {
                        "epoch": epoch,
                        "score_mode": score_mode,
                        "config": config_payload,
                        "metrics": _json_safe_metrics(evaluation),
                        "query_rng_state": evaluation["query_rng_state"],
                    },
                )
                _write_predictions(
                    output / "best_coef_predictions.csv", evaluation
                )
                if evaluation["reference_rows"]:
                    (output / "best_reference_predictions.json").write_text(
                        json.dumps(
                            evaluation["reference_rows"], indent=2
                        ) + "\n", encoding="utf-8"
                    )
            max_avg_coef = max(max_avg_coef, average_coef)
            min_loss = min(min_loss, evaluation["mse"] * 100)
            min_avg_loss = min(min_avg_loss, average_loss)
            _save_checkpoint(
                output / "last.pt", model, optimizer, scheduler,
                {
                    "epoch": epoch,
                    "score_mode": score_mode,
                    "config": config_payload,
                    "metrics": _json_safe_metrics(evaluation),
                },
            )
            log_func(
                "ReferenceEpoch[{}/{}] TrainObj {:.6f} TestMSE {:.6f} "
                "Coef {:.2f} AvgCoef {:.2f} BestCoef {:.2f}".format(
                    epoch, epoch_num, train_result["objective"],
                    evaluation["mse"], evaluation["coef"],
                    average_coef, max_coef,
                )
            )
    if best_result is None:
        raise RuntimeError("reference-delta run did not save a best checkpoint")
    # Loading the whole checkpoint on CUDA also moves the saved CPU RNG state,
    # but torch.set_rng_state requires a CPU ByteTensor.
    checkpoint = _load_checkpoint_cpu(output / "best_coef.pt")
    model.load_state_dict(checkpoint["state_dict"])
    current_rng = rng_state()
    reproduced = evaluate_reference_model(
        model, test_loader, reference_loader,
        dataset_config["dataset_name"], seed, best_epoch, score_mode,
        forced_query_rng=checkpoint["query_rng_state"],
    )
    restore_rng_state(current_rng)
    maximum_difference = float(np.max(np.abs(
        np.asarray(reproduced["predictions"])
        - np.asarray(best_result["predictions"])
    )))
    if maximum_difference != 0:
        raise RuntimeError("REFERENCE_CHECKPOINT_RELOAD_MISMATCH")
    consistency = [
        float(row["reference_prediction_std"])
        for row in best_result["reference_rows"]
    ]
    final = {
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "score_mode": score_mode,
        "best_coef": max_coef,
        "best_avg_coef": max_avg_coef,
        "min_loss_x100": min_loss,
        "min_avg_loss_x100": min_avg_loss,
        "best_epoch": best_epoch,
        "same_checkpoint": _json_safe_metrics(best_result),
        "checkpoint_reload_max_difference": maximum_difference,
        "reference_prediction_std_mean": (
            float(np.mean(consistency)) if consistency else None
        ),
        "reference_prediction_std_p90": (
            float(np.quantile(consistency, 0.9)) if consistency else None
        ),
        "total_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "added_parameters": auxiliary_parameters,
        "peak_gpu_memory_bytes": peak_memory,
        "mean_training_time_per_epoch_seconds": float(
            np.mean(epoch_train_times)
        ),
        "test_inference_time_seconds": best_result[
            "test_inference_time_seconds"
        ],
        "reference_cache_time_seconds": best_result[
            "reference_cache_time_seconds"
        ],
        "reference_bank_storage_bytes": Path(
            reference_bank_path
        ).stat().st_size,
        "reference_bank_hash": trace["reference_bank_hash"],
        "initial_pamfn_hash": initial_pamfn_hash,
        "config_hash": trace["config_hash"],
        "dataset_hash": trace["dataset_hash"],
    }
    (output / "final_metrics.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )
    return final
