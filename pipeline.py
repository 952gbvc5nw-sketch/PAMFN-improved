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
        batch_size=32, num_workers=2, segments=-1):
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


def _prepare_batch(
        batch, device, return_metadata=False, return_rubric=False):
    video, audio, flow, label, metadata = batch[:5]
    rubric = None
    valid_mask = None
    for extra in batch[5:]:
        if "valid_mask" in extra:
            valid_mask = extra["valid_mask"].to(device)
        elif "factor_mask" in extra:
            rubric = {
                name: value.to(device)
                for name, value in extra.items()
            }
    prepared = {
        "V": video.to(device),
        "F": flow.to(device),
        "A": audio.to(device),
    }, label.float().to(device)
    if valid_mask is not None:
        prepared[0]["valid_mask"] = valid_mask
    if return_metadata:
        prepared = prepared + (metadata,)
    if return_rubric:
        prepared = prepared + (rubric,)
    return prepared


def _spearman(predictions, labels):
    prediction = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target = np.asarray(labels, dtype=np.float64).reshape(-1)
    coefficient, _ = spearmanr(prediction, target)
    return float(coefficient)


def train_epoch(
        model, optimizer, lr_scheduler, dataloader,
        current_epoch, clip_grad=False, trace_callback=None,
        max_optimizer_steps=None):
    objective_losses = AverageMeter()
    mse_losses = AverageMeter()
    component_losses = {}
    predictions = []
    labels = []
    start = time.time()
    device = _device_for(model)
    model.train()
    set_epoch = getattr(dataloader.dataset, "set_epoch", None)
    if set_epoch is not None:
        set_epoch(current_epoch)
    sampler_set_epoch = getattr(
        dataloader.sampler, "set_epoch", None
    )
    if sampler_set_epoch is not None:
        sampler_set_epoch(current_epoch)

    optimizer_steps = 0
    for batch in dataloader:
        if (
                max_optimizer_steps is not None
                and optimizer_steps >= max_optimizer_steps):
            break
        model_input, label, metadata, rubric_labels = _prepare_batch(
            batch, device, return_metadata=True, return_rubric=True
        )
        if trace_callback is not None:
            trace_callback(
                current_epoch, metadata, dataloader.dataset
            )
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
            if rubric_labels is not None:
                other_info["rubric_labels"] = rubric_labels
            components = component_fn(prediction, label, **other_info)
            objective = components["objective"]
        mse = torch.mean(
            (prediction.reshape(-1) - label.reshape(-1)) ** 2
        )

        optimizer.zero_grad()
        objective.backward()
        temporal_scorer = getattr(model, "temporal_scorer", None)
        if temporal_scorer is not None:
            scorer_gradients = [
                parameter.grad.detach()
                for parameter in temporal_scorer.parameters()
                if parameter.grad is not None
            ]
            if scorer_gradients:
                scorer_grad_norm = torch.sqrt(sum(
                    torch.sum(gradient ** 2)
                    for gradient in scorer_gradients
                ))
            else:
                scorer_grad_norm = objective.detach() * 0.0
            beta_gradient = temporal_scorer.raw_beta.grad
            components["scorer_parameter_grad_norm"] = scorer_grad_norm
            components["scorer_beta_grad_abs"] = (
                beta_gradient.detach().abs()
                if beta_gradient is not None
                else objective.detach() * 0.0
            )
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        optimizer_steps += 1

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
        "optimizer_steps": optimizer_steps,
        # Match the official training-side scale in the epoch log.
        "coef": _spearman(predictions, labels),
    }


def test_epoch(model, dataloader, return_predictions=False):
    losses = AverageMeter()
    predictions = []
    labels = []
    start = time.time()
    device = _device_for(model)
    model.eval()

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

    result = {
        "time": time.time() - start,
        "loss_x100": losses.avg * 100,
        "coef": _spearman(predictions, labels) * 100,
        "prediction_std": float(np.std(predictions)),
    }
    if return_predictions:
        result["predictions"] = predictions
        result["labels"] = labels
    return result


def _format_loss_components(components):
    if "scorer_beta" in components:
        return (
            "Beta {beta:.4f} Temporal {mean:+.4f}/{std:.4f} "
            "Global {global_mean:+.4f}/{global_std:.4f} "
            "ResidualRatio {ratio:.4f} Grad {grad:.3e} "
            "BetaGrad {beta_grad:.3e} \t"
        ).format(
            beta=components["scorer_beta"],
            mean=components["scorer_temporal_residual_mean"],
            std=components["scorer_temporal_residual_std"],
            global_mean=components["scorer_global_logit_mean"],
            global_std=components["scorer_global_logit_std"],
            ratio=components["scorer_residual_to_global_ratio"],
            grad=components.get("scorer_parameter_grad_norm", 0.0),
            beta_grad=components.get("scorer_beta_grad_abs", 0.0),
        )
    if "coral_loss" in components:
        thresholds = [
            components[key] for key in sorted(components)
            if key.startswith("coral_threshold_")
        ]
        gaps = [
            components[key] for key in sorted(components)
            if key.startswith("coral_gap_")
        ]
        grades = [
            components[key] for key in sorted(components)
            if key.startswith("coral_grade_")
        ]
        return (
            "CORAL {loss:.4f} BinAcc {accuracy:.4f} "
            "Thresholds [{thresholds}] Gaps [{gaps}] "
            "Grades [{grades}] RankViolation {violation:.0f} "
            "AuxX100 {weighted:.4f} \t"
        ).format(
            loss=components["coral_loss"],
            accuracy=components["coral_binary_accuracy"],
            thresholds=",".join(
                f"{value:.4f}" for value in thresholds
            ),
            gaps=",".join(f"{value:.4f}" for value in gaps),
            grades=",".join(f"{value:.3f}" for value in grades),
            violation=components["coral_rank_violation"],
            weighted=components["weighted_auxiliary"] * 100,
        )
    if "grade_classification" in components:
        return (
            "GradeCE {grade:.4f} AuxX100 {weighted:.4f} \t"
        ).format(
            grade=components["grade_classification"],
            weighted=components["weighted_auxiliary"] * 100,
        )
    if "prototype_classification" in components:
        return (
            "ProtoCE {prototype:.4f} Order {order:.4f} "
            "AuxX100 {weighted:.4f} \t"
        ).format(
            prototype=components["prototype_classification"],
            order=components["prototype_order"],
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


def train_loop(
        model, optimizer, lr_scheduler,
        train_dataloader, test_dataloader, epoch_num,
        save_base_model="", save_final_model="", save_moniter="",
        log_func=None, clip_grad=False, trace_callback=None,
        best_metric_callback=None, epoch_end_callback=None):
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
            clip_grad=clip_grad,
            trace_callback=trace_callback,
        )
        test_result = test_epoch(
            model, test_dataloader,
            return_predictions=best_metric_callback is not None,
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

        is_best_coef = test_result["coef"] > max_coef
        if save_final_model and is_best_coef:
            _ensure_parent(save_final_model)
            torch.save(model.state_dict(), save_final_model)
            coefficient_of_saved_model = test_result["coef"]
        if best_metric_callback is not None and is_best_coef:
            best_metric_callback(current_epoch, test_result)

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
        if epoch_end_callback is not None:
            epoch_end_callback(current_epoch, model, test_result)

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
        seed=0, clip_grad=False):
    log_func = log_func or print
    setup_seed(seed)
    train_loader, test_loader = build_dataset(**dataset_kwargs)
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
    )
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
