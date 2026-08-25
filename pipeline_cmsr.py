import copy
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import AQADataset
from models.cmsr import (
    CMSRPretrainer,
    MODALITIES,
    shuffle_other_modalities,
)
from pipeline import (
    _spearman,
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
    test_epoch,
    train_loop,
    train_epoch,
)
from utils.reproducibility import (
    canonical_hash,
    file_sha256,
    rng_state,
    state_dict_sha256,
)


def _git_snapshot():
    def run(*arguments):
        return subprocess.check_output(
            ("git",) + arguments, stderr=subprocess.STDOUT, text=True
        ).strip()
    try:
        commit = run("rev-parse", "HEAD")
        branch = run("branch", "--show-current")
        diff_stat = run("diff", "--stat")
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("CMSR_GIT_COMMIT_UNAVAILABLE") from error
    if not commit:
        raise RuntimeError("CMSR_GIT_COMMIT_UNAVAILABLE")
    return {"branch": branch, "git_commit": commit, "git_diff_stat": diff_stat}


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _label_path(task, train=True):
    if task in ("TES", "PCS"):
        return os.path.join("data", "FISV", "train.txt" if train else "test.txt")
    return os.path.join("data", "RG", "train.txt" if train else "test.txt")


def _feature_paths(dataset_config):
    task = dataset_config["dataset_name"]
    prefix = "FISV" if task in ("TES", "PCS") else task
    return {
        "rgb": os.path.join(
            dataset_config["feat_dir"],
            "{}_rgb_{}.npy".format(prefix, dataset_config["rgb_feat"]),
        ),
        "flow": os.path.join(
            dataset_config["feat_dir"],
            "{}_flow_{}.npy".format(prefix, dataset_config["flow_feat"]),
        ),
        "audio": os.path.join(
            dataset_config["feat_dir"],
            "{}_audio_{}.npy".format(prefix, dataset_config["audio_feat"]),
        ),
    }


def _modality_checkpoint_hashes(model_config, task):
    config = model_config["model_conf"]
    return {
        name: file_sha256(os.path.join(
            config["ckpt_dir"],
            "{}_{}_{}.pth".format(task, name, config[key]),
        ))
        for name, key in (
            ("rgb", "rgb_ckpt_name"),
            ("flow", "flow_ckpt_name"),
            ("audio", "audio_ckpt_name"),
        )
    }


def _pretrain_source_paths(task, feats):
    config_name = "FISV" if task in ("TES", "PCS") else "RG"
    return {
        "main.py": Path("main.py"),
        "pipeline_cmsr.py": Path("pipeline_cmsr.py"),
        "models/cmsr.py": Path("models/cmsr.py"),
        "models/pamfn.py": Path("models/pamfn.py"),
        "datasets.py": Path("datasets.py"),
        "utils/reproducibility.py": Path("utils/reproducibility.py"),
        "config": Path("configs") / "{}_feats{}.py".format(
            config_name, feats
        ),
    }


def _build_pretrain_manifest(
        model_config, optimizer_config, dataset_config, mode,
        pretrain_epochs, initial_hash, initial_score_hash,
        test_access_count):
    task = dataset_config["dataset_name"]
    feats = int(dataset_config.get("feats", 2))
    feature_paths = _feature_paths(dataset_config)
    feature_hashes = {
        name: file_sha256(path) for name, path in feature_paths.items()
    }
    label_path = _label_path(task, True)
    source_paths = _pretrain_source_paths(task, feats)
    snapshot = _git_snapshot()
    scheduler_config = {
        "scheduler": "CosineAnnealingLR",
        "T_max": int(pretrain_epochs),
        "eta_min": min(float(optimizer_config["lr"]), 1e-6),
    }
    pretrain_config = {
        "model": model_config,
        "optimizer": optimizer_config,
        "scheduler": scheduler_config,
        "dataset": dataset_config,
        "mode": mode,
        "pretrain_epochs": int(pretrain_epochs),
        "mask_ratio": 0.25,
        "decoder_hidden_dim": 256,
    }
    return {
        "task": task,
        "seed": None,
        "feats": feats,
        "mode": mode,
        "mask_ratio": 0.25,
        "pretrain_epochs": int(pretrain_epochs),
        "optimizer_config": optimizer_config,
        "optimizer_config_hash": canonical_hash(optimizer_config),
        "scheduler_config": scheduler_config,
        "scheduler_config_hash": canonical_hash(scheduler_config),
        "feature_paths": feature_paths,
        "feature_hashes": feature_hashes,
        "label_path": label_path,
        "label_hash": file_sha256(label_path),
        "initial_pamfn_hash": initial_hash,
        "initial_score_head_hash": initial_score_hash,
        "source_commit": snapshot["git_commit"],
        "source_branch": snapshot["branch"],
        "source_diff_stat": snapshot["git_diff_stat"],
        "source_file_paths": {
            name: str(path) for name, path in source_paths.items()
        },
        "source_file_hashes": {
            name: file_sha256(path) for name, path in source_paths.items()
        },
        "pretrain_config": pretrain_config,
        "pretrain_config_hash": canonical_hash(pretrain_config),
        "test_access_count": int(test_access_count),
    }


def validate_pretrain_manifest(
        checkpoint, task, seed, feats=2, pretrain_epochs=50):
    manifest = checkpoint.get("pretrain_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("CMSR_PRETRAIN_MANIFEST_MISSING")
    expected = {
        "task": task,
        "seed": int(seed),
        "feats": int(feats),
        "mode": "cmsr",
        "mask_ratio": 0.25,
        "pretrain_epochs": int(pretrain_epochs),
        "test_access_count": 0,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError("CMSR_PRETRAIN_MANIFEST_MISMATCH: " + field)
    internal = {
        "task": checkpoint.get("task"),
        "seed": checkpoint.get("seed"),
        "mode": checkpoint.get("mode"),
        "pretrain_epochs": checkpoint.get("pretrain_epochs"),
        "test_access_count": checkpoint.get("test_access_count"),
    }
    for field, value in internal.items():
        if value != expected[field]:
            raise ValueError("CMSR_PRETRAIN_CHECKPOINT_MISMATCH: " + field)
    if canonical_hash(manifest["optimizer_config"]) != manifest.get(
            "optimizer_config_hash"):
        raise ValueError("CMSR_PRETRAIN_OPTIMIZER_HASH_MISMATCH")
    if canonical_hash(manifest["scheduler_config"]) != manifest.get(
            "scheduler_config_hash"):
        raise ValueError("CMSR_PRETRAIN_SCHEDULER_HASH_MISMATCH")
    if canonical_hash(manifest["pretrain_config"]) != manifest.get(
            "pretrain_config_hash"):
        raise ValueError("CMSR_PRETRAIN_CONFIG_HASH_MISMATCH")
    for name, path in manifest["feature_paths"].items():
        if file_sha256(path) != manifest["feature_hashes"].get(name):
            raise ValueError("CMSR_PRETRAIN_FEATURE_HASH_MISMATCH: " + name)
    if file_sha256(manifest["label_path"]) != manifest.get("label_hash"):
        raise ValueError("CMSR_PRETRAIN_LABEL_HASH_MISMATCH")
    for name, path in manifest["source_file_paths"].items():
        if file_sha256(path) != manifest["source_file_hashes"].get(name):
            raise ValueError("CMSR_PRETRAIN_SOURCE_HASH_MISMATCH: " + name)
    snapshot = _git_snapshot()
    if snapshot["git_commit"] != manifest.get("source_commit"):
        raise ValueError("CMSR_PRETRAIN_SOURCE_COMMIT_MISMATCH")
    if snapshot["git_diff_stat"]:
        raise ValueError("CMSR_PRETRAIN_SOURCE_DIRTY")
    return manifest


def _build_pretrain_loader(dataset_config, seed, shuffle=True):
    dataset = AQADataset(
        dataset_name=dataset_config["dataset_name"],
        feat_dir=dataset_config["feat_dir"],
        rgb_feat=dataset_config["rgb_feat"],
        flow_feat=dataset_config["flow_feat"],
        audio_feat=dataset_config["audio_feat"],
        squeeze_rgb_feat="mean",
        segments=dataset_config.get("segments", -1),
        is_train=True,
        training_seed=seed,
        return_valid_mask=True,
        return_crop_metadata=True,
    )
    return DataLoader(
        dataset,
        batch_size=dataset_config["batch_size"],
        shuffle=shuffle,
        pin_memory=False,
        num_workers=dataset_config["num_workers"],
    )


def _build_mechanism_loader(dataset_config, seed):
    dataset = AQADataset(
        dataset_name=dataset_config["dataset_name"],
        feat_dir=dataset_config["feat_dir"],
        rgb_feat=dataset_config["rgb_feat"],
        flow_feat=dataset_config["flow_feat"],
        audio_feat=dataset_config["audio_feat"],
        squeeze_rgb_feat="mean",
        segments=dataset_config.get("segments", -1),
        is_train=True,
        deterministic_crop_seed=seed,
        return_valid_mask=True,
        return_crop_metadata=True,
    )
    dataset.set_epoch(0)
    return DataLoader(
        dataset,
        batch_size=dataset_config["batch_size"],
        shuffle=False,
        pin_memory=False,
        num_workers=dataset_config["num_workers"],
    )


def _build_supervised_loaders(dataset_config):
    common = {
        "dataset_name": dataset_config["dataset_name"],
        "feat_dir": dataset_config["feat_dir"],
        "rgb_feat": dataset_config["rgb_feat"],
        "flow_feat": dataset_config["flow_feat"],
        "audio_feat": dataset_config["audio_feat"],
        "squeeze_rgb_feat": "mean",
        "segments": dataset_config.get("segments", -1),
        "return_crop_metadata": True,
    }
    train_dataset = AQADataset(is_train=True, **common)
    test_dataset = AQADataset(is_train=False, **common)
    train_loader = DataLoader(
        train_dataset, batch_size=dataset_config["batch_size"],
        shuffle=True, pin_memory=False,
        num_workers=dataset_config["num_workers"],
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, pin_memory=False,
        num_workers=dataset_config["num_workers"],
    )
    return train_loader, test_loader


def _prepare_pretrain_batch(batch, device):
    video, audio, flow, _, metadata = batch[:5]
    valid_mask = None
    for extra in batch[5:]:
        if "valid_mask" in extra:
            valid_mask = extra["valid_mask"]
    if valid_mask is None:
        raise ValueError("CMSR_REQUIRES_VALID_MASK")
    return (
        {
            "V": video.to(device),
            "F": flow.to(device),
            "A": audio.to(device),
        },
        valid_mask.to(device),
        list(metadata["sample_id"]),
        metadata,
    )


def _gradient_norm(parameters):
    values = [
        parameter.grad.detach()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not values:
        return 0.0
    return float(torch.sqrt(sum(torch.sum(value ** 2) for value in values)).item())


def _trainable_rows(pamfn, system, mode):
    target_ids = {id(value) for value in system.target_embeddings.parameters()}
    decoder_ids = {id(value) for value in system.recovery_heads.parameters()}
    token_ids = {id(value) for value in system.mask_tokens.parameters()}
    rows = []
    for name, parameter in system.named_parameters():
        parameter_id = id(parameter)
        if parameter_id in target_ids:
            group = "frozen_target_embedding"
        elif parameter_id in decoder_ids:
            group = "recovery_decoder"
        elif parameter_id in token_ids:
            group = "mask_token"
        elif name.startswith("pamfn.model_r"):
            group = "rgb_branch"
        elif name.startswith("pamfn.model_f"):
            group = "flow_branch"
        elif name.startswith("pamfn.model_a"):
            group = "audio_branch"
        else:
            group = "mixed_fusion_or_score"
        rows.append({
            "mode": mode,
            "group": group,
            "parameter": name,
            "numel": int(parameter.numel()),
            "requires_grad": bool(parameter.requires_grad),
        })
    return rows


def _write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def go_cmsr_pretrain(
        model_config, optimizer_config, dataset_config, mode, output_dir,
        seed=0, pretrain_epochs=50, log_func=None):
    if mode not in ("temporal_masked_recovery", "cmsr"):
        raise ValueError("CMSR pretraining requires temporal or cmsr mode")
    if pretrain_epochs not in (1, 50):
        raise ValueError("CMSR pretraining is frozen at 50 epochs; smoke uses 1")
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    loader = _build_pretrain_loader(dataset_config, seed, shuffle=True)
    pamfn = build_model(**model_config)
    initial_hash = state_dict_sha256(pamfn.state_dict())
    initial_score_head = copy.deepcopy(pamfn.fc.state_dict())
    initial_score_hash = state_dict_sha256(initial_score_head)
    system = CMSRPretrainer(pamfn, mode)
    parameters = [
        value for name, value in system.named_parameters()
        if value.requires_grad and not name.startswith("target_embeddings.")
    ]
    if optimizer_config["optim"] == "AdamW":
        optimizer = torch.optim.AdamW(parameters, lr=optimizer_config["lr"])
    elif optimizer_config["optim"] == "Adam":
        optimizer = torch.optim.Adam(parameters, lr=optimizer_config["lr"])
    else:
        optimizer = torch.optim.SGD(
            parameters, lr=optimizer_config["lr"], momentum=0.9,
            weight_decay=optimizer_config.get("weight_decay") or 0.0,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=pretrain_epochs,
        eta_min=min(optimizer_config["lr"], 1e-6),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system.to(device)
    history = []
    mask_rows = []
    mask_digest = hashlib.sha256()
    access = {"train": 0, "test": 0}
    started = time.time()
    for epoch in range(pretrain_epochs):
        loader.dataset.set_epoch(epoch)
        system.train()
        epoch_losses = []
        modality_losses = {name: [] for name in MODALITIES}
        steps = 0
        for batch_index, batch in enumerate(loader):
            inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(
                batch, device
            )
            access["train"] += len(sample_ids)
            result = system(
                inputs, valid_mask, sample_ids,
                dataset_config["dataset_name"], seed, epoch, batch_index,
            )
            optimizer.zero_grad()
            result["loss"].backward()
            decoder_gradient = _gradient_norm(
                system.recovery_heads.parameters()
            )
            mixed_gradient = _gradient_norm(
                list(system.pamfn.stage1.parameters())
                + list(system.pamfn.stage2.parameters())
            )
            target_gradient = _gradient_norm(
                system.target_embeddings.parameters()
            )
            optimizer.step()
            steps += 1
            value = float(result["loss"].detach().item())
            epoch_losses.append(value)
            modality_losses[result["target_modality"]].append(value)
            mask_digest.update(json.dumps(
                result["mask_trace"], separators=(",", ":")
            ).encode("utf-8"))
            for sample_id, start, length, valid_count in result["mask_trace"]:
                mask_rows.append({
                    "mode": mode,
                    "epoch": epoch,
                    "batch_index": batch_index,
                    "target_modality": result["target_modality"],
                    "sample_id": sample_id,
                    "final_mask_start": start,
                    "final_mask_length": length,
                    "final_valid_length": valid_count,
                })
        scheduler.step()
        row = {
            "epoch": epoch,
            "mode": mode,
            "optimizer_steps": steps,
            "recovery_loss": float(np.mean(epoch_losses)),
            "first_batch_loss": float(epoch_losses[0]),
            "last_batch_loss": float(epoch_losses[-1]),
            "early_modality_cycle_loss": (
                float(np.mean(epoch_losses[:3]))
                if len(epoch_losses) >= 6 else None
            ),
            "late_modality_cycle_loss": (
                float(np.mean(epoch_losses[3:6]))
                if len(epoch_losses) >= 6 else None
            ),
            "decoder_gradient_norm": decoder_gradient,
            "mixed_gradient_norm": mixed_gradient,
            "target_gradient_norm": target_gradient,
        }
        for name in MODALITIES:
            row[name + "_loss"] = (
                float(np.mean(modality_losses[name]))
                if modality_losses[name] else None
            )
        history.append(row)
        log_func(
            "CMSRPretrain[{}/{}] mode={} steps={} loss={:.6f} "
            "first/last={:.6f}/{:.6f} cycles={}/{} decoder_grad={:.3e} "
            "mixed_grad={:.3e} target_grad={:.3e}".format(
                epoch, pretrain_epochs, mode, steps, row["recovery_loss"],
                row["first_batch_loss"], row["last_batch_loss"],
                row["early_modality_cycle_loss"],
                row["late_modality_cycle_loss"],
                decoder_gradient, mixed_gradient, target_gradient,
            )
        )
    supervised_state = system.pamfn_state_for_supervised(initial_score_head)
    checkpoint_name = (
        "cmsr_pretrain_final.pt" if mode == "cmsr"
        else "temporal_recovery_pretrain_final.pt"
    )
    manifest = _build_pretrain_manifest(
        model_config, optimizer_config, dataset_config, mode,
        pretrain_epochs, initial_hash, initial_score_hash,
        access["test"],
    )
    manifest["seed"] = int(seed)
    payload = {
        "mode": mode,
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "pretrain_epochs": int(pretrain_epochs),
        "system_state_dict": system.state_dict(),
        "supervised_pamfn_state_dict": supervised_state,
        "initial_score_head_state_dict": initial_score_head,
        "pretrain_initial_pamfn_hash": initial_hash,
        "supervised_initial_score_head_hash": initial_score_hash,
        "mask_trace_hash": mask_digest.hexdigest(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_state": rng_state(),
        "test_access_count": access["test"],
        "pretrain_manifest": manifest,
        "pretrain_manifest_hash": canonical_hash(manifest),
        "history": history,
    }
    torch.save(payload, output / checkpoint_name)
    trace = {
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "mode": mode,
        "branch": manifest["source_branch"],
        "git_commit": manifest["source_commit"],
        "git_diff_stat": manifest["source_diff_stat"],
        "config_hash": canonical_hash({
            "model": model_config,
            "optimizer": optimizer_config,
            "dataset": dataset_config,
            "pretrain_epochs": pretrain_epochs,
            "mask_ratio": 0.25,
            "decoder_hidden_dim": 256,
        }),
        "dataset_feature_hashes": manifest["feature_hashes"],
        "train_label_hash": manifest["label_hash"],
        "pretrain_initial_pamfn_hash": initial_hash,
        "supervised_initial_score_head_hash": initial_score_hash,
        "modality_checkpoint_hashes": _modality_checkpoint_hashes(
            model_config, dataset_config["dataset_name"]
        ),
        "mask_trace_hash": mask_digest.hexdigest(),
        "test_access_count": access["test"],
        "pretrain_manifest_hash": canonical_hash(manifest),
        "elapsed_seconds": time.time() - started,
        "system_parameter_count": sum(
            value.numel() for value in system.parameters()
        ),
        "trainable_parameter_count": sum(
            value.numel() for value in parameters
        ),
        "decoder_parameter_count": sum(
            value.numel() for value in system.recovery_heads.parameters()
        ),
        "mask_token_parameter_count": sum(
            value.numel() for value in system.mask_tokens.parameters()
        ),
    }
    (output / "pretrain_trace.json").write_text(
        json.dumps(trace, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "pretrain_loss_history.jsonl").open(
            "w", encoding="utf-8") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    _write_csv(
        output / "trainable_parameter_audit.csv",
        _trainable_rows(pamfn, system, mode),
    )
    _write_csv(output / "mask_audit.csv", mask_rows)
    return {"checkpoint": str(output / checkpoint_name), **trace, "history": history}


def go_cmsr_supervised_smoke(
        model_config, optimizer_config, scheduler_config, dataset_config,
        mode, output_dir, seed=0, pretrain_checkpoint="", log_func=None):
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    train_loader, test_loader = _build_supervised_loaders(dataset_config)
    model = build_model(**model_config)
    initial_score_hash = state_dict_sha256(model.fc.state_dict())
    if mode != "none":
        checkpoint = _load_checkpoint(pretrain_checkpoint)
        if checkpoint["mode"] != mode:
            raise ValueError("CMSR_PRETRAIN_MODE_MISMATCH")
        model.load_state_dict(checkpoint["supervised_pamfn_state_dict"])
        if state_dict_sha256(model.fc.state_dict()) != initial_score_hash:
            raise RuntimeError("CMSR_SCORE_HEAD_REINITIALIZATION_MISMATCH")
    optimizer = build_optimizer(
        model, model_name=model_config["model_name"], **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    order_digest = hashlib.sha256()
    crop_digest = hashlib.sha256()

    def trace_callback(epoch, metadata, dataset):
        del dataset
        sample_ids = list(metadata["sample_id"])
        crop_starts = metadata["crop_start"].tolist()
        order_digest.update("\n".join(sample_ids).encode("utf-8"))
        crop_digest.update("\n".join(
            "{}:{}:{}".format(epoch, sample_id, int(start))
            for sample_id, start in zip(sample_ids, crop_starts)
        ).encode("utf-8"))

    train_result = train_epoch(
        model, optimizer, scheduler, train_loader, 0,
        trace_callback=trace_callback,
        max_optimizer_steps=2,
    )
    test_result = test_epoch(model, test_loader)
    state = copy.deepcopy(model.state_dict())
    torch.save({"state_dict": state}, output / "supervised_smoke.pt")
    reloaded = build_model(**model_config)
    reloaded.load_state_dict(_load_checkpoint(
        output / "supervised_smoke.pt"
    )["state_dict"])
    reload_difference = max(
        float(torch.max(torch.abs(
            state[name].detach().cpu()
            - reloaded.state_dict()[name].detach().cpu()
        )).item())
        for name in state
    )
    result = {
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "mode": mode,
        "optimizer_steps": train_result["optimizer_steps"],
        "train_mse_x100": train_result["mse_x100"],
        "test_coef": test_result["coef"],
        "test_loss_x100": test_result["loss_x100"],
        "initial_score_head_hash": initial_score_hash,
        "supervised_train_order_hash": order_digest.hexdigest(),
        "supervised_crop_trace_hash": crop_digest.hexdigest(),
        "recovery_modules_in_supervised_checkpoint": any(
            name.startswith(("recovery_heads", "mask_tokens", "target_embeddings"))
            for name in state
        ),
        "checkpoint_reload_max_difference": reload_difference,
    }
    (output / "supervised_smoke.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _load_pretrain_system(model_config, checkpoint_path, expected_mode,
                          expected_task, expected_seed, device):
    checkpoint = _load_checkpoint(checkpoint_path)
    expected = {
        "mode": expected_mode,
        "task": expected_task,
        "seed": int(expected_seed),
        "pretrain_epochs": 50,
        "test_access_count": 0,
    }
    for name, value in expected.items():
        if checkpoint.get(name) != value:
            raise ValueError(
                "CMSR_MECHANISM_CHECKPOINT_MISMATCH: {} expected {} got {}"
                .format(name, value, checkpoint.get(name))
            )
    pamfn = build_model(**model_config)
    system = CMSRPretrainer(pamfn, expected_mode)
    system.load_state_dict(checkpoint["system_state_dict"])
    system.to(device).eval()
    return system, checkpoint


def _condition_metrics(system, loader, task, seed, condition,
                       permutations):
    if condition not in ("aligned", "temporal_shuffle", "cross_video_shuffle"):
        raise ValueError("unknown CMSR mechanism condition")
    shuffle_kind = {
        "aligned": None,
        "temporal_shuffle": "temporal",
        "cross_video_shuffle": "cross_video",
    }[condition]
    if permutations != (1 if shuffle_kind is None else 10):
        raise ValueError("CMSR mechanism permutations are frozen at 1/10")

    device = next(system.parameters()).device
    totals = {
        name: {
            "loss_sum": 0.0,
            "count": 0,
            "predictions": [],
            "targets": [],
        }
        for name in MODALITIES
    }
    changed_positions = 0
    eligible_positions = 0
    with torch.no_grad():
        for permutation in range(permutations):
            for batch_index, batch in enumerate(loader):
                inputs, valid_mask, sample_ids, _ = _prepare_pretrain_batch(
                    batch, device
                )
                modality = MODALITIES[batch_index % len(MODALITIES)]
                evaluated_inputs = inputs
                if shuffle_kind is not None:
                    evaluated_inputs = shuffle_other_modalities(
                        inputs, valid_mask, modality, shuffle_kind,
                        seed_parts=(
                            task, seed, condition, permutation, batch_index,
                        ),
                    )
                    valid = valid_mask.to(dtype=torch.bool)
                    for name in MODALITIES:
                        if name == modality:
                            continue
                        original = inputs[name]
                        shuffled = evaluated_inputs[name]
                        reduced = torch.any(
                            original.ne(shuffled).reshape(
                                original.shape[0], original.shape[1], -1
                            ),
                            dim=2,
                        )
                        changed_positions += int((reduced & valid).sum().item())
                        eligible_positions += int(valid.sum().item())
                result = system(
                    evaluated_inputs, valid_mask, sample_ids,
                    task, seed, 0, batch_index,
                    target_modality=modality,
                )
                mask = result["loss_mask"]
                count = int(mask.sum().item())
                row = totals[modality]
                row["loss_sum"] += float(result["loss"].item()) * count
                row["count"] += count
                row["predictions"].append(
                    F.normalize(result["prediction"][mask], dim=-1).cpu()
                )
                row["targets"].append(
                    F.normalize(result["target"][mask], dim=-1).cpu()
                )

    rows = {}
    overall_loss_sum = 0.0
    overall_count = 0
    for modality, values in totals.items():
        if values["count"] == 0:
            raise RuntimeError("CMSR_MECHANISM_EMPTY_MODALITY: " + modality)
        prediction = torch.cat(values["predictions"], dim=0)
        target = torch.cat(values["targets"], dim=0)
        prediction_variance = float(
            prediction.var(dim=0, unbiased=False).mean().item()
        )
        target_variance = float(
            target.var(dim=0, unbiased=False).mean().item()
        )
        rows[modality] = {
            "loss": values["loss_sum"] / values["count"],
            "masked_positions": values["count"],
            "prediction_variance": prediction_variance,
            "target_variance": target_variance,
            "variance_ratio": prediction_variance / max(target_variance, 1e-12),
        }
        overall_loss_sum += values["loss_sum"]
        overall_count += values["count"]
    return {
        "condition": condition,
        "permutations": int(permutations),
        "overall_loss": overall_loss_sum / overall_count,
        "shuffle_changed_fraction": (
            changed_positions / eligible_positions
            if eligible_positions else None
        ),
        "modalities": rows,
    }


def go_cmsr_mechanism_audit(
        model_config, dataset_config, temporal_checkpoint, cmsr_checkpoint,
        output_dir, seed=0, log_func=None):
    """Evaluate the frozen, label-free mechanism gate on official train data."""
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    loader = _build_mechanism_loader(dataset_config, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = dataset_config["dataset_name"]

    temporal, temporal_payload = _load_pretrain_system(
        model_config, temporal_checkpoint, "temporal_masked_recovery",
        task, seed, device,
    )
    temporal_metrics = _condition_metrics(
        temporal, loader, task, seed, "aligned", 1
    )
    temporal_initial_hash = temporal_payload["pretrain_initial_pamfn_hash"]
    temporal_mask_hash = temporal_payload["mask_trace_hash"]
    del temporal, temporal_payload
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cmsr, cmsr_payload = _load_pretrain_system(
        model_config, cmsr_checkpoint, "cmsr", task, seed, device
    )
    if cmsr_payload["pretrain_initial_pamfn_hash"] != temporal_initial_hash:
        raise ValueError("CMSR_MECHANISM_INITIALIZATION_MISMATCH")
    if cmsr_payload["mask_trace_hash"] != temporal_mask_hash:
        raise ValueError("CMSR_MECHANISM_MASK_TRACE_MISMATCH")
    cmsr_metrics = {
        "aligned": _condition_metrics(
            cmsr, loader, task, seed, "aligned", 1
        ),
        "temporal_shuffle": _condition_metrics(
            cmsr, loader, task, seed, "temporal_shuffle", 10
        ),
        "cross_video_shuffle": _condition_metrics(
            cmsr, loader, task, seed, "cross_video_shuffle", 10
        ),
    }
    for condition in ("temporal_shuffle", "cross_video_shuffle"):
        if cmsr_metrics[condition]["shuffle_changed_fraction"] <= 0:
            raise RuntimeError("CMSR_MECHANISM_SHUFFLE_INEFFECTIVE: " + condition)

    result = {
        "task": task,
        "seed": int(seed),
        "audit_split": "official_train_only",
        "audit_uses_labels": False,
        "audit_crop_seed": int(seed),
        "target_rotation": list(MODALITIES),
        "temporal_recovery": {"aligned": temporal_metrics},
        "cmsr": cmsr_metrics,
    }
    (output / "mechanism_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    log_func(
        "CMSR mechanism audit: task={} temporal={:.6f} aligned={:.6f} "
        "temporal_shuffle={:.6f} cross_video_shuffle={:.6f}".format(
            task, temporal_metrics["overall_loss"],
            cmsr_metrics["aligned"]["overall_loss"],
            cmsr_metrics["temporal_shuffle"]["overall_loss"],
            cmsr_metrics["cross_video_shuffle"]["overall_loss"],
        )
    )
    return result


def _same_checkpoint_metrics(predictions, labels):
    prediction = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    residual = prediction - target
    prediction_std = float(prediction.std())
    target_std = float(target.std())
    return {
        "srcc": _spearman(prediction, target) * 100.0,
        "mse": float(np.mean(residual ** 2)),
        "mae": float(np.mean(np.abs(residual))),
        "signed_bias": float(np.mean(residual)),
        "prediction_mean": float(prediction.mean()),
        "prediction_std": prediction_std,
        "prediction_min": float(prediction.min()),
        "prediction_max": float(prediction.max()),
        "ground_truth_mean": float(target.mean()),
        "ground_truth_std": target_std,
        "std_ratio": prediction_std / max(target_std, 1e-12),
        "score_collapse": prediction_std / max(target_std, 1e-12) < 0.10,
        "sample_count": int(target.size),
    }


def go_cmsr_stage_a(
        model_config, optimizer_config, scheduler_config, dataset_config,
        epoch_num, mode, output_dir, seed=0, pretrain_checkpoint="",
        save_moniter="", clip_grad=False, log_func=None):
    """Run one frozen Stage-A method through the unchanged Legacy loop."""
    if mode not in ("none", "temporal_masked_recovery", "cmsr"):
        raise ValueError("unknown CMSR Stage-A mode")
    if mode != "none" and not pretrain_checkpoint:
        raise ValueError("CMSR Stage-A pretraining checkpoint is required")
    log_func = log_func or print
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_seed(seed)
    train_loader, test_loader = _build_supervised_loaders(dataset_config)
    model = build_model(**model_config)
    initial_score_hash = state_dict_sha256(model.fc.state_dict())
    pretrain_trace = None
    if mode != "none":
        checkpoint = _load_checkpoint(pretrain_checkpoint)
        expected = {
            "mode": mode,
            "task": dataset_config["dataset_name"],
            "seed": int(seed),
            "pretrain_epochs": 50,
            "test_access_count": 0,
        }
        for name, value in expected.items():
            if checkpoint.get(name) != value:
                raise ValueError(
                    "CMSR_STAGE_A_CHECKPOINT_MISMATCH: {}".format(name)
                )
        model.load_state_dict(checkpoint["supervised_pamfn_state_dict"])
        if state_dict_sha256(model.fc.state_dict()) != initial_score_hash:
            raise RuntimeError("CMSR_STAGE_A_SCORE_HEAD_MISMATCH")
        pretrain_trace = {
            "pretrain_initial_pamfn_hash": checkpoint[
                "pretrain_initial_pamfn_hash"
            ],
            "mask_trace_hash": checkpoint["mask_trace_hash"],
        }

    optimizer = build_optimizer(
        model, model_name=model_config["model_name"], **optimizer_config
    )
    scheduler = build_lr_scheduler(optimizer, **scheduler_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    order_digest = hashlib.sha256()
    crop_digest = hashlib.sha256()
    best_observation = {}

    def trace_callback(epoch, metadata, dataset):
        del dataset
        sample_ids = list(metadata["sample_id"])
        crop_starts = metadata["crop_start"].tolist()
        order_digest.update("\n".join(sample_ids).encode("utf-8"))
        crop_digest.update("\n".join(
            "{}:{}:{}".format(epoch, sample_id, int(start))
            for sample_id, start in zip(sample_ids, crop_starts)
        ).encode("utf-8"))

    def best_metric_callback(epoch, test_result):
        best_observation.clear()
        best_observation.update({
            "epoch": int(epoch),
            "predictions": list(test_result["predictions"]),
            "labels": list(test_result["labels"]),
        })

    best_path = output / "best_coef.pt"
    results = train_loop(
        model, optimizer, scheduler, train_loader, test_loader,
        epoch_num=epoch_num,
        save_final_model=str(best_path),
        save_moniter=save_moniter,
        log_func=log_func,
        clip_grad=clip_grad,
        trace_callback=trace_callback,
        best_metric_callback=best_metric_callback,
    )
    if not best_observation:
        raise RuntimeError("CMSR_STAGE_A_BEST_OBSERVATION_MISSING")
    best_state = _load_checkpoint(best_path)
    model.load_state_dict(best_state)
    same_checkpoint = _same_checkpoint_metrics(
        best_observation["predictions"], best_observation["labels"]
    )
    same_checkpoint["epoch"] = best_observation["epoch"]
    same_checkpoint["metric_source"] = "original_legacy_best_epoch_test_pass"
    if abs(same_checkpoint["srcc"] - results[1]) > 1e-8:
        raise RuntimeError("CMSR_STAGE_A_BEST_CHECKPOINT_MISMATCH")

    state_names = tuple(best_state)
    result = {
        "task": dataset_config["dataset_name"],
        "seed": int(seed),
        "mode": mode,
        "evaluation_protocol": "legacy",
        "epoch_num": int(epoch_num),
        "best_avg_coef": float(results[0]),
        "best_coef": float(results[1]),
        "min_avg_loss_x100": float(results[2]),
        "min_loss_x100": float(results[3]),
        "same_checkpoint": same_checkpoint,
        "initial_score_head_hash": initial_score_hash,
        "supervised_train_order_hash": order_digest.hexdigest(),
        "supervised_crop_trace_hash": crop_digest.hexdigest(),
        "recovery_modules_in_scoring_checkpoint": any(
            name.startswith((
                "recovery_heads", "mask_tokens", "target_embeddings",
            ))
            for name in state_names
        ),
        "pretrain_trace": pretrain_trace,
        **_git_snapshot(),
    }
    (output / "stage_a_result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
