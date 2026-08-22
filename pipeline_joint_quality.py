import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from pipeline import (
    _prepare_batch,
    _spearman,
    build_dataset,
    build_lr_scheduler,
    build_model,
    build_optimizer,
    setup_seed,
    test_epoch,
)
from utils.utils import AverageMeter


class JointQualitySystem(nn.Module):
    def __init__(self, models, quality_objective):
        super().__init__()
        self.models = nn.ModuleDict(models)
        self.quality_objective = quality_objective

    def forward_action(self, action, model_input):
        return self.models[action](model_input)

    def parameter_counts(self):
        private = sum(
            parameter.numel()
            for model in self.models.values()
            for parameter in model.parameters()
        )
        private_trainable = sum(
            parameter.numel()
            for model in self.models.values()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        quality = sum(
            parameter.numel()
            for parameter in self.quality_objective.parameters()
        )
        return {
            "private_models": private,
            "private_models_trainable": private_trainable,
            "quality_objective": quality,
            "total": private + quality,
            "total_trainable": private_trainable + quality,
        }


def build_joint_datasets(dataset_configs):
    train_loaders = {}
    test_loaders = {}
    for action, config in dataset_configs.items():
        train_loaders[action], test_loaders[action] = build_dataset(
            **config
        )
    return train_loaders, test_loaders


def build_joint_models(model_configs, quality_objective):
    return JointQualitySystem(
        {
            action: build_model(**config)
            for action, config in model_configs.items()
        },
        quality_objective,
    )


def _next_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _prototype_gradient(objective, action):
    parameter = objective.prototype_parameter(action)
    if parameter.grad is None:
        return torch.zeros_like(parameter)
    return parameter.grad.detach().clone()


def train_joint_epoch(
        system, optimizer, train_loaders, actions,
        prototype_weight, order_scale, relation_weight=0.0,
        clip_grad=False):
    if tuple(actions) != system.quality_objective.actions:
        raise ValueError("action order does not match quality objective")
    action_count = len(actions)
    if relation_weight < 0 or not np.isfinite(relation_weight):
        raise ValueError("relation_weight must be finite and non-negative")
    if (
            relation_weight > 0
            and system.quality_objective.quality_mode
            != "joint_independent"):
        raise ValueError(
            "relation loss is only valid for joint_independent"
        )
    device = next(system.parameters()).device
    meters = {
        action: {
            name: AverageMeter()
            for name in ("mse", "objective", "prototype", "order")
        }
        for action in actions
    }
    predictions = {action: [] for action in actions}
    labels = {action: [] for action in actions}
    gradient_norms = {action: [] for action in actions}
    relation_gradient_norms = {action: [] for action in actions}
    relation_meter = AverageMeter()
    iterators = {
        action: iter(train_loaders[action]) for action in actions
    }
    steps = max(len(train_loaders[action]) for action in actions)
    start = time.time()
    system.train()

    for _ in range(steps):
        optimizer.zero_grad()
        for action in actions:
            batch, iterators[action] = _next_batch(
                train_loaders[action], iterators[action]
            )
            model_input, target = _prepare_batch(batch, device)
            prediction, info = system.forward_action(
                action, model_input
            )
            quality_embedding = info.get("quality_embedding")
            if quality_embedding is None:
                raise RuntimeError(
                    f"{action} did not return quality_embedding"
                )
            mse = torch.mean(
                (prediction.reshape(-1) - target.reshape(-1)) ** 2
            )
            quality = system.quality_objective.loss_components(
                action, quality_embedding, target.reshape(-1)
            )
            auxiliary = (
                quality["prototype_classification"]
                + order_scale * quality["prototype_order"]
            )
            objective = mse + prototype_weight * auxiliary
            if not torch.isfinite(objective):
                raise FloatingPointError(
                    f"non-finite objective for {action}"
                )

            gradient_before = _prototype_gradient(
                system.quality_objective, action
            )
            (objective / action_count).backward()
            gradient_after = _prototype_gradient(
                system.quality_objective, action
            )
            contribution = gradient_after - gradient_before
            gradient_norms[action].append(float(
                torch.norm(contribution, p=2).cpu().item()
            ))

            batch_size = target.shape[0]
            meters[action]["mse"].update(
                float(mse.detach().item()), batch_size
            )
            meters[action]["objective"].update(
                float(objective.detach().item()), batch_size
            )
            meters[action]["prototype"].update(
                float(quality["prototype_classification"].detach().item()),
                batch_size,
            )
            meters[action]["order"].update(
                float(quality["prototype_order"].detach().item()),
                batch_size,
            )
            predictions[action].extend(
                prediction.detach().cpu().reshape(-1).tolist()
            )
            labels[action].extend(
                target.detach().cpu().reshape(-1).tolist()
            )
            del prediction, info, quality_embedding, objective, auxiliary

        if relation_weight > 0:
            relation_loss = (
                system.quality_objective.cross_action_relation_loss()
            )
            gradients_before = {
                action: _prototype_gradient(
                    system.quality_objective, action
                )
                for action in actions
            }
            (relation_weight * relation_loss).backward()
            for action in actions:
                relation_gradient = (
                    _prototype_gradient(
                        system.quality_objective, action
                    )
                    - gradients_before[action]
                )
                relation_gradient_norms[action].append(float(
                    torch.norm(relation_gradient, p=2).cpu().item()
                ))
            relation_meter.update(float(relation_loss.detach().item()))
            del relation_loss, gradients_before

        if clip_grad:
            torch.nn.utils.clip_grad_norm_(system.parameters(), 2)
        for parameter in system.parameters():
            if parameter.grad is not None and not torch.isfinite(
                    parameter.grad).all():
                raise FloatingPointError("non-finite joint gradient")
        optimizer.step()

    mean_gradient_norms = {
        action: float(np.mean(values))
        for action, values in gradient_norms.items()
    }
    gradient_total = sum(mean_gradient_norms.values())
    gradient_ratios = {
        action: (
            value / gradient_total if gradient_total > 0 else 0.0
        )
        for action, value in mean_gradient_norms.items()
    }
    mean_relation_gradient_norms = {
        action: (
            float(np.mean(values)) if values else 0.0
        )
        for action, values in relation_gradient_norms.items()
    }
    return {
        "time": time.time() - start,
        "steps": steps,
        "cross_action_relation": relation_meter.avg,
        "weighted_cross_action_relation": (
            float(relation_weight) * relation_meter.avg
        ),
        "relation_weight": float(relation_weight),
        "actions": {
            action: {
                "mse": meters[action]["mse"].avg,
                "objective": meters[action]["objective"].avg,
                "prototype_classification":
                    meters[action]["prototype"].avg,
                "prototype_order": meters[action]["order"].avg,
                "srcc": _spearman(
                    predictions[action], labels[action]
                ),
                "prototype_gradient_norm":
                    mean_gradient_norms[action],
                "gradient_contribution_ratio":
                    gradient_ratios[action],
                "relation_gradient_norm":
                    mean_relation_gradient_norms[action],
            }
            for action in actions
        },
    }


def evaluate_joint(system, test_loaders, actions):
    results = {
        action: test_epoch(system.models[action], test_loaders[action])
        for action in actions
    }
    return {
        "actions": results,
        "macro_coef": float(np.mean([
            results[action]["coef"] for action in actions
        ])),
        "macro_mse": float(np.mean([
            results[action]["loss_x100"] / 100.0
            for action in actions
        ])),
    }


def _rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_joint_checkpoint(
        path, system, optimizer, scheduler, epoch, global_step,
        best_metrics, histories, training_config=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    objective = system.quality_objective
    checkpoint = {
        "models": {
            action: system.models[action].state_dict()
            for action in objective.actions
        },
        "quality_projectors": {
            action: system.models[action].quality_projector.state_dict()
            for action in objective.actions
        },
        "quality_objective": objective.state_dict(),
        "quality_mode": objective.quality_mode,
        "actions": objective.actions,
        "action_to_id": objective.action_to_id,
        "thresholds": {
            action: objective.thresholds_for(action).detach().cpu()
            for action in objective.actions
        },
        "optimizer": optimizer.state_dict(),
        "scheduler": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metrics": best_metrics,
        "histories": histories,
        "training_config": training_config or {},
        "rng_states": _rng_state(),
    }
    temporary = path + ".tmp"
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def load_joint_checkpoint(
        path, system, optimizer=None, scheduler=None,
        restore_rng=True):
    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    objective = system.quality_objective
    if tuple(checkpoint["actions"]) != objective.actions:
        raise ValueError("checkpoint action order does not match")
    if checkpoint["quality_mode"] != objective.quality_mode:
        raise ValueError("checkpoint quality_mode does not match")
    for action in objective.actions:
        system.models[action].load_state_dict(
            checkpoint["models"][action]
        )
    objective.load_state_dict(checkpoint["quality_objective"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint["scheduler"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if restore_rng:
        _restore_rng_state(checkpoint["rng_states"])
    return checkpoint


def _tensor_tree_to_lists(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {
            key: _tensor_tree_to_lists(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_tensor_tree_to_lists(item) for item in value]
    return value


def _save_quality_history(path, history):
    temporary = path + ".tmp"
    torch.save(history, temporary)
    os.replace(temporary, path)


def _append_json(path, value):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def run_joint_training(
        model_configs, dataset_configs, quality_objective,
        optimizer_config, scheduler_config, actions, joint_epochs,
        output_dir, prototype_weight=1e-4, order_scale=0.1,
        relation_weight=0.0,
        seed=0, clip_grad=False, resume="", log_func=None):
    log_func = log_func or print
    setup_seed(seed)
    random.seed(seed)
    train_loaders, test_loaders = build_joint_datasets(
        dataset_configs
    )
    system = build_joint_models(model_configs, quality_objective)
    optimizer = build_optimizer(system, **optimizer_config)
    scheduler = build_lr_scheduler(
        optimizer, **scheduler_config
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    system.to(device)
    os.makedirs(output_dir, exist_ok=True)

    histories = {
        "test_coef": {action: [] for action in actions},
        "test_mse": {action: [] for action in actions},
        "macro_coef": [],
        "macro_mse": [],
    }
    best_metrics = {
        "macro_coef": float("-inf"),
        "macro_mse_at_best": float("inf"),
        "macro_best_avg_coef": float("-inf"),
        "epoch": -1,
        "per_action_best_coef": {
            action: float("-inf") for action in actions
        },
        "per_action_best_avg_coef": {
            action: float("-inf") for action in actions
        },
        "per_action_min_mse": {
            action: float("inf") for action in actions
        },
        "per_action_at_common": {},
    }
    start_epoch = 0
    global_step = 0
    quality_history = []
    if resume:
        checkpoint = load_joint_checkpoint(
            resume, system, optimizer, scheduler
        )
        saved_relation_weight = float(
            checkpoint.get("training_config", {}).get(
                "relation_weight", 0.0
            )
        )
        if not np.isclose(
                saved_relation_weight, relation_weight,
                rtol=0.0, atol=1e-12):
            raise ValueError(
                "checkpoint relation_weight does not match current run"
            )
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        histories = checkpoint["histories"]
        best_metrics = checkpoint["best_metrics"]
        history_path = os.path.join(output_dir, "quality_history.pt")
        if os.path.exists(history_path):
            try:
                quality_history = torch.load(
                    history_path, map_location="cpu", weights_only=False
                )
            except TypeError:
                quality_history = torch.load(
                    history_path, map_location="cpu"
                )

    counts = system.parameter_counts()
    log_func(
        "Parameter counts: "
        + ", ".join(f"{key}={value}" for key, value in counts.items())
    )
    log_func(
        "Joint loaders: "
        + ", ".join(
            f"{action}={len(train_loaders[action])} batches"
            for action in actions
        )
        + f"; balanced steps/epoch={max(len(loader) for loader in train_loaders.values())}"
    )

    for epoch in range(start_epoch, joint_epochs):
        train_result = train_joint_epoch(
            system,
            optimizer,
            train_loaders,
            actions,
            prototype_weight,
            order_scale,
            relation_weight=relation_weight,
            clip_grad=clip_grad,
        )
        global_step += train_result["steps"]
        if scheduler is not None:
            scheduler.step(epoch + 1)
        test_result = evaluate_joint(system, test_loaders, actions)
        if (
                not np.isfinite(test_result["macro_coef"])
                or not np.isfinite(test_result["macro_mse"])):
            raise FloatingPointError("non-finite joint evaluation metric")
        histories["macro_coef"].append(test_result["macro_coef"])
        histories["macro_mse"].append(test_result["macro_mse"])
        macro_average_coef = float(np.mean(
            histories["macro_coef"][-10:]
        ))
        best_metrics["macro_best_avg_coef"] = max(
            best_metrics["macro_best_avg_coef"], macro_average_coef
        )

        for action in actions:
            coef = test_result["actions"][action]["coef"]
            mse = test_result["actions"][action]["loss_x100"] / 100.0
            histories["test_coef"][action].append(coef)
            histories["test_mse"][action].append(mse)
            average_coef = float(np.mean(
                histories["test_coef"][action][-10:]
            ))
            best_metrics["per_action_best_coef"][action] = max(
                best_metrics["per_action_best_coef"][action], coef
            )
            best_metrics["per_action_best_avg_coef"][action] = max(
                best_metrics["per_action_best_avg_coef"][action],
                average_coef,
            )
            best_metrics["per_action_min_mse"][action] = min(
                best_metrics["per_action_min_mse"][action], mse
            )

        diagnostics = system.quality_objective.diagnostics()
        quality_history.append({
            "epoch": epoch,
            "global_step": global_step,
            "diagnostics": diagnostics,
        })
        quality_history_path = os.path.join(
            output_dir, "quality_history.pt"
        )
        _save_quality_history(quality_history_path, quality_history)

        epoch_record = {
            "quality_mode": system.quality_objective.quality_mode,
            "actions": list(actions),
            "relation_weight": float(relation_weight),
            "epoch": epoch,
            "global_step": global_step,
            "train": train_result,
            "test": test_result,
            "quality": _tensor_tree_to_lists(diagnostics),
        }
        _append_json(
            os.path.join(output_dir, "joint_history.jsonl"),
            epoch_record,
        )

        improved = test_result["macro_coef"] > best_metrics["macro_coef"]
        if improved:
            best_metrics["macro_coef"] = test_result["macro_coef"]
            best_metrics["macro_mse_at_best"] = test_result["macro_mse"]
            best_metrics["epoch"] = epoch
            best_metrics["per_action_at_common"] = {
                action: {
                    "coef": test_result["actions"][action]["coef"],
                    "mse": (
                        test_result["actions"][action]["loss_x100"]
                        / 100.0
                    ),
                }
                for action in actions
            }
        save_joint_checkpoint(
            os.path.join(output_dir, "last_common.pt"),
            system,
            optimizer,
            scheduler,
            epoch,
            global_step,
            best_metrics,
            histories,
            training_config={
                "prototype_weight": float(prototype_weight),
                "order_scale": float(order_scale),
                "relation_weight": float(relation_weight),
            },
        )
        if improved:
            save_joint_checkpoint(
                os.path.join(output_dir, "best_macro_common.pt"),
                system,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_metrics,
                histories,
                training_config={
                    "prototype_weight": float(prototype_weight),
                    "order_scale": float(order_scale),
                    "relation_weight": float(relation_weight),
                },
            )

        action_text = " | ".join(
            (
                f"{action}: test_coef={test_result['actions'][action]['coef']:.2f} "
                f"test_mse={test_result['actions'][action]['loss_x100'] / 100.0:.6f} "
                f"ProtoCE={train_result['actions'][action]['prototype_classification']:.4f} "
                f"Order={train_result['actions'][action]['prototype_order']:.4f} "
                f"Grad={train_result['actions'][action]['prototype_gradient_norm']:.3e} "
                f"Ratio={train_result['actions'][action]['gradient_contribution_ratio']:.3f}"
            )
            for action in actions
        )
        log_func(
            f"JointEpoch[{epoch}/{joint_epochs}] steps={train_result['steps']} "
            f"time={train_result['time']:.1f}s macro_coef={test_result['macro_coef']:.2f} "
            f"macro_avg_coef={macro_average_coef:.2f} "
            f"macro_mse={test_result['macro_mse']:.6f} "
            f"Relation={train_result['cross_action_relation']:.6f} "
            f"WeightedRelation={train_result['weighted_cross_action_relation']:.3e} "
            f"DistanceVar={diagnostics.get('adjacent_distance_variance_mean', 0.0):.6f} "
            f"OrdinalViol={diagnostics['ordinal_violations']} "
            f"Collapse={diagnostics.get('prototype_collapse_count', 0)} | "
            f"{action_text}"
        )

    return system, best_metrics, counts
