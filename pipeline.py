import hashlib
import json
import os
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from datasets import AQADataset
from utils.utils import AverageMeter


def build_dataset(
        dataset_name, feat_dir, rgb_feat, flow_feat, audio_feat,
        batch_size=32, num_workers=2, segments=-1,
        return_sample_id=False, audit_crop=False,
        return_audit_metadata=False):
    """Build the official full train/test loaders without split overrides."""
    train_dataset = AQADataset(
        dataset_name=dataset_name,
        feat_dir=feat_dir,
        rgb_feat=rgb_feat,
        flow_feat=flow_feat,
        audio_feat=audio_feat,
        squeeze_rgb_feat="mean",
        segments=segments,
        is_train=True,
        sequence_sampling="legacy",
        return_sample_id=return_sample_id,
        audit_crop=audit_crop,
        return_audit_metadata=return_audit_metadata,
    )
    test_dataset = AQADataset(
        dataset_name=dataset_name,
        feat_dir=feat_dir,
        rgb_feat=rgb_feat,
        flow_feat=flow_feat,
        audio_feat=audio_feat,
        squeeze_rgb_feat="mean",
        segments=segments,
        is_train=False,
        sequence_sampling="legacy",
        return_sample_id=return_sample_id,
        audit_crop=audit_crop,
        return_audit_metadata=return_audit_metadata,
    )
    # Intentionally match the official repository: no private generator and
    # no custom worker_init_fn. This preserves its shuffle/crop RNG path.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def build_model(model_name, model_conf=None):
    if model_name == "pamfn_base":
        from models.pamfn import BaseModel
        return BaseModel(**model_conf)
    if model_name == "pamfn_final":
        from models.pamfn import PAMFN
        return PAMFN(**model_conf)
    raise ValueError(f"model: {model_name} is not supported")


def build_optimizer(
        model, optim, lr, momentum=0.9, weight_decay=None,
        reduce_fc_lr=False, model_name=None):
    if reduce_fc_lr and model_name == "pamfn_final":
        fc_ids = {id(parameter) for parameter in model.fc.parameters()}
        other_parameters = [
            parameter for parameter in model.parameters()
            if id(parameter) not in fc_ids
        ]
        parameter_groups = [
            {"params": model.fc.parameters(), "lr": lr * 0.1},
            {"params": other_parameters},
        ]
    else:
        parameter_groups = model.parameters()

    if optim == "Adam":
        return torch.optim.Adam(parameter_groups, lr=lr)
    if optim == "SGD":
        return torch.optim.SGD(
            parameter_groups,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if optim == "AdamW":
        # The official code does not pass its configured weight_decay here.
        return torch.optim.AdamW(parameter_groups, lr=lr)
    raise ValueError(f"optimizer: {optim} is not supported")


def build_lr_scheduler(
        optimizer, scheduler, epoch_num, scheduler_steps,
        lr_min=5e-6, warmup_lr_init=5e-6, decay_rate=0.1):
    if scheduler == "none":
        return None
    from utils.lr_scheduler import build_scheduler

    return build_scheduler(
        optimizer,
        scheduler,
        epoch_num,
        scheduler_steps,
        decay_rate=decay_rate,
        lr_min=lr_min,
        warmup_lr_init=warmup_lr_init,
    )


def _device_for(model):
    return next(model.parameters()).device


def _prepare_batch(batch, device):
    video, audio, flow, label, _ = batch
    return {
        "V": video.to(device),
        "F": flow.to(device),
        "A": audio.to(device),
    }, label.float().to(device)


def _spearman(predictions, labels):
    prediction = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target = np.asarray(labels, dtype=np.float64).reshape(-1)
    coefficient, _ = spearmanr(prediction, target)
    return float(coefficient)


def _update_sample_trace_hashes(
        metadata, sample_order_hasher, crop_trace_hasher):
    if not isinstance(metadata, dict):
        return
    sample_ids = metadata.get("sample_id", [])
    for index, sample_id in enumerate(sample_ids):
        sample_order_hasher.update(
            (str(sample_id) + "\n").encode("utf-8")
        )
        trace = {
            "sample_id": str(sample_id),
            "original_length": int(metadata[
                "original_length"
            ][index]),
            "crop_start": int(metadata["crop_start"][index]),
            "crop_stop": int(metadata["crop_stop"][index]),
            "padded": int(metadata["padded"][index]),
        }
        if crop_trace_hasher is not None:
            crop_trace_hasher.update(
                (json.dumps(trace, sort_keys=True) + "\n").encode("utf-8")
            )


def _update_rng_hash(digest):
    digest.update(torch.get_rng_state().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.cpu().numpy().tobytes())


def train_epoch(
        model, optimizer, lr_scheduler, dataloader,
        current_epoch, clip_grad=False, total_epochs=None,
        sample_order_hasher=None, crop_trace_hasher=None):
    objective_losses = AverageMeter()
    mse_losses = AverageMeter()
    component_losses = {}
    predictions = []
    labels = []
    start = time.time()
    device = _device_for(model)
    contrastive_epoch = getattr(
        model, "set_ordinal_contrastive_epoch", None
    )
    if contrastive_epoch is not None and total_epochs is not None:
        contrastive_epoch(current_epoch, total_epochs)
    model.train()

    for batch in dataloader:
        if sample_order_hasher is not None:
            _update_sample_trace_hashes(
                batch[4], sample_order_hasher, crop_trace_hasher
            )
        model_input, label = _prepare_batch(batch, device)
        prediction, other_info = model(model_input)
        component_fn = getattr(
            model, "call_training_loss_components", None
        )
        if component_fn is None:
            training_loss = getattr(
                model, "call_training_loss", model.call_loss
            )
            objective = training_loss(
                prediction, label, **other_info
            )
            components = {}
        else:
            components = component_fn(
                prediction, label, **other_info
            )
            objective = components["objective"]
        mse = torch.mean(
            (prediction.reshape(-1) - label.reshape(-1)) ** 2
        )

        optimizer.zero_grad()
        objective.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()

        batch_size = label.shape[0]
        objective_losses.update(objective.item(), batch_size)
        mse_losses.update(mse.detach().item(), batch_size)
        for name, value in components.items():
            if name == "objective":
                continue
            component_losses.setdefault(
                name, AverageMeter()
            ).update(value.detach().item(), batch_size)
        predictions.extend(
            prediction.detach().cpu().reshape(-1).tolist()
        )
        labels.extend(label.detach().cpu().reshape(-1).tolist())

    if lr_scheduler is not None:
        lr_scheduler.step(current_epoch + 1)
    return {
        "time": time.time() - start,
        "mse_x100": mse_losses.avg * 100,
        "objective_x100": objective_losses.avg * 100,
        "components": {
            name: meter.avg
            for name, meter in component_losses.items()
        },
        # Match the official training-side scale in the epoch log.
        "coef": _spearman(predictions, labels),
    }


def test_epoch(model, dataloader, evaluation_rng_hasher=None):
    losses = AverageMeter()
    predictions = []
    labels = []
    start = time.time()
    device = _device_for(model)
    model.eval()
    if evaluation_rng_hasher is not None:
        _update_rng_hash(evaluation_rng_hasher)

    with torch.no_grad():
        for batch in dataloader:
            model_input, label = _prepare_batch(batch, device)
            prediction, other_info = model(model_input)
            loss = model.call_loss(
                prediction, label, **other_info
            )
            losses.update(loss.item(), label.shape[0])
            predictions.extend(
                prediction.detach().cpu().reshape(-1).tolist()
            )
            labels.extend(label.detach().cpu().reshape(-1).tolist())

    prediction_array = np.asarray(predictions, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.float64)
    prediction_std = float(np.std(prediction_array))
    ground_truth_std = float(np.std(label_array))
    std_ratio = prediction_std / max(ground_truth_std, 1e-12)
    error = prediction_array - label_array
    return {
        "time": time.time() - start,
        "loss_x100": losses.avg * 100,
        "mse": losses.avg,
        "coef": _spearman(predictions, labels) * 100,
        "prediction_std": prediction_std,
        "prediction_mean": float(np.mean(prediction_array)),
        "prediction_min": float(np.min(prediction_array)),
        "prediction_max": float(np.max(prediction_array)),
        "ground_truth_std": ground_truth_std,
        "ground_truth_mean": float(np.mean(label_array)),
        "mae": float(np.mean(np.abs(error))),
        "signed_bias": float(np.mean(error)),
        "std_ratio": std_ratio,
        "score_collapse": bool(
            prediction_std < 1e-4 or std_ratio < 0.1
        ),
    }


def _format_loss_components(components):
    if "grade_classification" in components:
        return (
            "GradeCE {grade:.4f} AuxX100 {weighted:.4f} \t"
        ).format(
            grade=components["grade_classification"],
            weighted=components["weighted_auxiliary"] * 100,
        )
    if "prototype_classification" in components:
        contrastive = ""
        if "ordinal_contrastive" in components:
            positions = ",".join(
                f"{components.get(f'prototype_position_{index}', 0):+.3f}"
                for index in range(4)
            )
            gaps = ",".join(
                f"{components.get(f'prototype_gap_{index}', 0):+.3f}"
                for index in range(1, 4)
            )
            contrastive = (
                "Contrast {loss:.4f} Eta {eta:.2f} "
                "Anchor {anchor:.3f} Triplet {triplet:.0f} "
                "Active {active:.3f} Sim {positive:+.3f}/{negative:+.3f} "
                "Margin {margin_min:.3f}/{margin_mean:.3f}/"
                "{margin_max:.3f} Fallback {fallback:.0f} "
                "P[{positions}] G[{gaps}] "
            ).format(
                loss=components["ordinal_contrastive"],
                eta=components["contrastive_warmup"],
                anchor=components["valid_anchor_ratio"],
                triplet=components["triplet_count"],
                active=components["active_hinge_ratio"],
                positive=components["positive_similarity"],
                negative=components["negative_similarity"],
                margin_min=components["margin_min"],
                margin_mean=components["margin_mean"],
                margin_max=components["margin_max"],
                fallback=components["contrastive_margin_fallback"],
                positions=positions,
                gaps=gaps,
            )
        return (
            "ProtoCE {prototype:.4f} Order {order:.4f} "
            "{contrastive}AuxX100 {weighted:.4f} \t"
        ).format(
            prototype=components["prototype_classification"],
            order=components["prototype_order"],
            contrastive=contrastive,
            weighted=components["weighted_auxiliary"] * 100,
        )
    if "rank_loss" in components:
        return (
            "RankLoss {loss:.4f} AuxX100 {weighted:.4f} \t"
        ).format(
            loss=components["rank_loss"],
            weighted=components["weighted_auxiliary"] * 100,
        )
    if "list_loss" in components:
        return (
            "ListLoss {loss:.4f} AuxX100 {weighted:.4f} \t"
        ).format(
            loss=components["list_loss"],
            weighted=components["weighted_auxiliary"] * 100,
        )
    return ""


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


def _model_state_hash(model, include=None, exclude=None):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if include is not None and not include(name):
            continue
        if exclude is not None and exclude(name):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _canonical_hash(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def train_loop(
        model, optimizer, lr_scheduler,
        train_dataloader, test_dataloader, epoch_num,
        save_base_model="", save_final_model="", save_moniter="",
        log_func=None, clip_grad=False, diagnostics_jsonl="",
        sample_order_hasher=None, crop_trace_hasher=None,
        evaluation_rng_hasher=None):
    log_func = log_func or print
    max_coef = 0.0
    max_avg_coef = 0.0
    min_loss = 10.0
    min_avg_loss = 10.0
    coefficient_of_saved_model = 0.0
    test_losses = []
    test_coefs = []
    nan_coef_epochs = 0

    for current_epoch in range(epoch_num):
        train_result = train_epoch(
            model,
            optimizer,
            lr_scheduler,
            train_dataloader,
            current_epoch,
            total_epochs=epoch_num,
            clip_grad=clip_grad,
            sample_order_hasher=sample_order_hasher,
            crop_trace_hasher=crop_trace_hasher,
        )
        test_result = test_epoch(
            model, test_dataloader,
            evaluation_rng_hasher=evaluation_rng_hasher,
        )
        test_losses.append(test_result["loss_x100"])
        test_coefs.append(test_result["coef"])
        nan_coef_epochs += int(
            not np.isfinite(test_result["coef"])
        )
        average_loss = np.mean(test_losses[-10:])
        average_coef = np.mean(test_coefs[-10:])

        if save_base_model:
            better = (
                save_moniter == "avg_coef"
                and average_coef > max_avg_coef
            ) or (
                save_moniter == "avg_loss"
                and average_loss < min_avg_loss
            )
            if better:
                _ensure_parent(save_base_model)
                torch.save(model, save_base_model)
                coefficient_of_saved_model = test_result["coef"]

        if save_final_model and test_result["coef"] > max_coef:
            _ensure_parent(save_final_model)
            torch.save(model.state_dict(), save_final_model)
            coefficient_of_saved_model = test_result["coef"]

        max_coef = max(max_coef, test_result["coef"])
        max_avg_coef = max(max_avg_coef, average_coef)
        min_loss = min(min_loss, test_result["loss_x100"])
        min_avg_loss = min(min_avg_loss, average_loss)
        component_text = _format_loss_components(
            train_result["components"]
        )
        log_func(
            "Epoch[{0}/{1}] \t"
            "Time: {train_time:.1f}/{test_time:.1f} \t"
            "Loss {train_loss:.4f}/{test_loss:.4f} \t"
            "Objective {objective:.4f} \t"
            "{component_text}"
            "Avg_loss {avg_loss:.2f}/{min_avg_loss:.2f}\t"
            "Coef {train_coef:.2f}/{test_coef:.2f} \t"
            "TestStd {prediction_std:.6f} \t"
            "Avg_coef {avg_coef:.2f}/{max_avg_coef:.2f} \t"
            "BestCoef {max_coef:.2f}\t BestLoss {min_loss:.2f}\t".format(
                current_epoch,
                epoch_num,
                train_time=train_result["time"],
                test_time=test_result["time"],
                train_loss=train_result["mse_x100"],
                test_loss=test_result["loss_x100"],
                objective=train_result["objective_x100"],
                component_text=component_text,
                avg_loss=average_loss,
                min_avg_loss=min_avg_loss,
                train_coef=train_result["coef"],
                test_coef=test_result["coef"],
                prediction_std=test_result["prediction_std"],
                avg_coef=average_coef,
                max_avg_coef=max_avg_coef,
                max_coef=max_coef,
                min_loss=min_loss,
            )
        )
        if diagnostics_jsonl:
            _ensure_parent(diagnostics_jsonl)
            epoch_record = {
                "epoch": current_epoch,
                "train_mse_x100": train_result["mse_x100"],
                "train_objective_x100": train_result["objective_x100"],
                "train_coef": train_result["coef"],
                "test_loss_x100": test_result["loss_x100"],
                "test_coef": test_result["coef"],
                "test_prediction_std": test_result["prediction_std"],
                "test_mae": test_result["mae"],
                "test_signed_bias": test_result["signed_bias"],
                "test_ground_truth_std": test_result[
                    "ground_truth_std"
                ],
                "test_std_ratio": test_result["std_ratio"],
                "test_score_collapse": test_result["score_collapse"],
                "train_time": train_result["time"],
                "test_time": test_result["time"],
                "components": train_result["components"],
            }
            with open(
                    diagnostics_jsonl, "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(epoch_record) + "\n")

    log_func(
        f"evaluation diagnostics: nan coef epochs={nan_coef_epochs}"
    )
    return (
        max_avg_coef,
        max_coef,
        min_avg_loss,
        min_loss,
        coefficient_of_saved_model,
    )


def go(
        model_kwargs, optimizer_kwargs, lr_scheduler_kwargs,
        dataset_kwargs, epoch_num, save_base_model="",
        save_final_model="", save_moniter="", log_func=None,
        seed=0, clip_grad=False, diagnostics_jsonl="",
        reproducibility_audit=""):
    log_func = log_func or print
    setup_seed(seed)
    effective_dataset_kwargs = dict(dataset_kwargs)
    if reproducibility_audit:
        effective_dataset_kwargs["return_audit_metadata"] = True
    train_loader, test_loader = build_dataset(
        **effective_dataset_kwargs
    )
    model = build_model(**model_kwargs)
    optimizer = build_optimizer(
        model,
        model_name=model_kwargs["model_name"],
        **optimizer_kwargs,
    )
    scheduler = build_lr_scheduler(
        optimizer, **lr_scheduler_kwargs
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)
    order_hasher = hashlib.sha256() if reproducibility_audit else None
    crop_hasher = hashlib.sha256() if reproducibility_audit else None
    evaluation_rng_hasher = (
        hashlib.sha256() if reproducibility_audit else None
    )
    audit = None
    if diagnostics_jsonl:
        _ensure_parent(diagnostics_jsonl)
        with open(diagnostics_jsonl, "w", encoding="utf-8"):
            pass
    if reproducibility_audit:
        fairness_model_kwargs = json.loads(json.dumps(
            model_kwargs, default=str
        ))
        fairness_model_kwargs.get("model_conf", {})[
            "ordinal_contrastive_mode"
        ] = "controlled_experiment_variable"
        audit = {
            "seed": seed,
            "initial_model_sha256": _model_state_hash(model),
            "initial_pamfn_sha256": _model_state_hash(
                model,
                exclude=lambda name: name.startswith("quality_")
                or name == "ordinal_thresholds",
            ),
            "quality_projector_sha256": _model_state_hash(
                model,
                include=lambda name: name.startswith(
                    "quality_projector."
                ),
            ),
            "prototype_sha256": _model_state_hash(
                model,
                include=lambda name: name == "quality_prototypes",
            ),
            "axis_sha256": _model_state_hash(
                model,
                include=lambda name: name == "quality_axis",
            ),
            "config_sha256": _canonical_hash({
                "model": model_kwargs,
                "optimizer": optimizer_kwargs,
                "scheduler": lr_scheduler_kwargs,
                "dataset": dataset_kwargs,
                "epochs": epoch_num,
            }),
            "fairness_config_sha256": _canonical_hash({
                "model": fairness_model_kwargs,
                "optimizer": optimizer_kwargs,
                "scheduler": lr_scheduler_kwargs,
                "dataset": dataset_kwargs,
                "epochs": epoch_num,
            }),
            "train_samples": len(train_loader.dataset),
            "batch_size": train_loader.batch_size,
            "train_order_sha256": None,
            "crop_trace_sha256": None,
            "evaluation_rng_sha256": None,
        }
        _ensure_parent(reproducibility_audit)
        with open(reproducibility_audit, "w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
    results = train_loop(
        model,
        optimizer,
        scheduler,
        train_loader,
        test_loader,
        epoch_num=epoch_num,
        save_base_model=save_base_model,
        save_moniter=save_moniter,
        save_final_model=save_final_model,
        log_func=log_func,
        clip_grad=clip_grad,
        diagnostics_jsonl=diagnostics_jsonl,
        sample_order_hasher=order_hasher,
        crop_trace_hasher=crop_hasher,
        evaluation_rng_hasher=evaluation_rng_hasher,
    )
    if reproducibility_audit:
        audit["train_order_sha256"] = order_hasher.hexdigest()
        audit["crop_trace_sha256"] = crop_hasher.hexdigest()
        audit["evaluation_rng_sha256"] = (
            evaluation_rng_hasher.hexdigest()
        )
        with open(reproducibility_audit, "w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
    log_func(
        f"best avg coef: {results[0] / 100:.4f}\t"
        f"best coef: {results[1] / 100:.4f}\t"
        f"min avg loss: {results[2] / 100:.6f}\t"
        f"min loss: {results[3] / 100:.6f}\t"
        "coef of saved model: "
        f"{results[4] / 100:.4f}"
    )
    return results


def _load_state_dict(path):
    try:
        value = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict) and "state_dict" in value:
        return value["state_dict"]
    return value


def test_model(
        model_kwargs, dataset_kwargs, ckpt_path="",
        log_func=None, seed=0):
    log_func = log_func or print
    setup_seed(seed)
    _, test_loader = build_dataset(**dataset_kwargs)
    model = build_model(**model_kwargs)
    model.load_state_dict(_load_state_dict(ckpt_path))
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)
    result = test_epoch(model, test_loader)
    log_func(
        f"Coef: {result['coef'] / 100:.4f}\t"
        f"Loss: {result['loss_x100'] / 100:.6f}"
    )
    return result


def print_flops(model_kwargs):
    from thop import clever_format, profile

    model = build_model(**model_kwargs)
    data_in = {
        "V": torch.zeros(1, 70, 1024),
        "F": torch.zeros(1, 70, 1024),
        "A": torch.zeros(1, 70, 768),
    }
    macs, params = profile(model, inputs=(data_in,))
    return clever_format([macs, params], "%.3f")


def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_info(info, logger=None, print_log=True):
    if logger is not None:
        logger.info(info)
    elif print_log:
        print(info)
