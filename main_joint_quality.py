import argparse
import math
import os

from datasets import get_train_quality_thresholds
from models.shared_quality import QUALITY_MODES, SharedQualityObjective
from pipeline import setup_seed
from pipeline_joint_quality import run_joint_training


RG_ACTIONS = ("Ball", "Clubs", "Hoop", "Ribbon")
NUM_GRADES = 4
PROTOTYPE_DIM = 128
PROTOTYPE_WEIGHT = 1e-4
TEMPERATURE = 0.1
ORDER_MARGIN = 0.1
ORDER_SCALE = 0.1
RELATION_WEIGHTS = (1e-4, 5e-4, 1e-3)


def _parse_bool(value):
    value = value.lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parser_args():
    parser = argparse.ArgumentParser(
        description="Action-balanced RG ordered-quality infrastructure"
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument(
        "--actions", nargs="+", required=True, choices=RG_ACTIONS
    )
    parser.add_argument(
        "--quality_mode", required=True, choices=QUALITY_MODES
    )
    parser.add_argument("--joint_epochs", type=int, required=True)
    parser.add_argument("--residual_rho", type=float, default=0.1)
    parser.add_argument(
        "--cross_relation_loss", type=_parse_bool, default=False
    )
    parser.add_argument(
        "--relation_weight", type=float, default=1e-4
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    if tuple(args.actions) != RG_ACTIONS:
        parser.error(
            "phase-1 requires --actions Ball Clubs Hoop Ribbon in "
            "this canonical order"
        )
    if args.joint_epochs < 1:
        parser.error("--joint_epochs must be positive")
    if not math.isfinite(args.residual_rho) or args.residual_rho <= 0:
        parser.error("--residual_rho must be finite and positive")
    if args.cross_relation_loss:
        if args.quality_mode != "joint_independent":
            parser.error(
                "--cross_relation_loss true requires "
                "--quality_mode joint_independent"
            )
        if args.relation_weight not in RELATION_WEIGHTS:
            parser.error(
                "--relation_weight must be one of 0.0001, 0.0005, "
                "0.001 in phase 1"
            )
    if not args.output_dir:
        args.output_dir = os.path.join(
            "results",
            "shared_quality_v1",
            (
                f"{args.quality_mode}_relation_"
                f"{args.relation_weight:g}_seed{args.seed}"
                if args.cross_relation_loss
                else f"{args.quality_mode}_seed{args.seed}"
            ),
        )
    return args


def build_joint_configs(args):
    import configs.RG_feats2 as config

    current = config.multi_modality
    thresholds = {
        action: get_train_quality_thresholds(action, NUM_GRADES)
        for action in args.actions
    }
    dataset_configs = {}
    model_configs = {}
    for action in args.actions:
        dataset_configs[action] = {
            "dataset_name": action,
            "feat_dir": args.feat_dir,
            "rgb_feat": config.features["V"],
            "flow_feat": config.features["F"],
            "audio_feat": config.features["A"],
            "batch_size": current["batch_size"],
            "num_workers": current["num_workers"],
        }
        model_configs[action] = {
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
                "ordinal_quality_thresholds": thresholds[action],
                "ordinal_num_grades": NUM_GRADES,
                "ordinal_prototype_dim": PROTOTYPE_DIM,
                "quality_embedding_only": True,
            },
        }
    optimizer_config = {
        "optim": current["optim"],
        "lr": current["lr"],
        "weight_decay": current["weight_decay"],
        "reduce_fc_lr": False,
    }
    scheduler_config = {
        "scheduler": current["lr_scheduler"],
        "epoch_num": args.joint_epochs,
        "scheduler_steps": [],
        "lr_min": current["lr_min"],
        "warmup_lr_init": current["warmup_lr_init"],
        "decay_rate": 0.1,
    }
    quality_objective = SharedQualityObjective(
        actions=args.actions,
        thresholds=thresholds,
        quality_mode=args.quality_mode,
        num_grades=NUM_GRADES,
        prototype_dim=PROTOTYPE_DIM,
        temperature=TEMPERATURE,
        order_margin=ORDER_MARGIN,
        residual_rho=args.residual_rho,
    )
    return (
        model_configs,
        dataset_configs,
        optimizer_config,
        scheduler_config,
        quality_objective,
        current,
        thresholds,
    )


def main():
    args = parser_args()
    if args.gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    setup_seed(args.seed)
    (
        model_configs,
        dataset_configs,
        optimizer_config,
        scheduler_config,
        quality_objective,
        current,
        thresholds,
    ) = build_joint_configs(args)

    print(
        f"Joint RG run: mode={args.quality_mode} "
        f"actions={','.join(args.actions)} seed={args.seed} "
        f"joint_epochs={args.joint_epochs}"
    )
    print(
        "Evaluation protocol: original PAMFN train/test split, legacy "
        "crop, full-sequence test, and per-epoch SRCC/MSE"
    )
    print(
        "Objective: mean_action[MSE + "
        f"{PROTOTYPE_WEIGHT:g}*(ProtoCE + {ORDER_SCALE:g}*Order)]"
        + (
            f" + {args.relation_weight:g}*Relation; "
            if args.cross_relation_loss else "; "
        )
        + f"grades={NUM_GRADES}; dim={PROTOTYPE_DIM}; "
        f"temperature={TEMPERATURE:g}; margin={ORDER_MARGIN:g}; "
        f"residual_rho={args.residual_rho:g}"
    )
    for action in args.actions:
        print(
            f"{action} train-only quantiles: "
            + ", ".join(f"{value:.6f}" for value in thresholds[action])
        )

    _, best_metrics, counts = run_joint_training(
        model_configs=model_configs,
        dataset_configs=dataset_configs,
        quality_objective=quality_objective,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
        actions=args.actions,
        joint_epochs=args.joint_epochs,
        output_dir=args.output_dir,
        prototype_weight=PROTOTYPE_WEIGHT,
        order_scale=ORDER_SCALE,
        relation_weight=(
            args.relation_weight if args.cross_relation_loss else 0.0
        ),
        seed=args.seed,
        clip_grad=current["clip_grad"],
        resume=args.resume,
    )
    print(f"Best common macro: {best_metrics}")
    print(f"Parameter counts: {counts}")


if __name__ == "__main__":
    main()
