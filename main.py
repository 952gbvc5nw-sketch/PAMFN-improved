import argparse
import copy
import hashlib
import json
import math
import os
from functools import partial

from datasets import (
    RG_RUBRIC_FACTORS,
    clean_train_grade_centers,
    get_train_quality_thresholds,
    load_or_create_clean_split,
    rubric_normalization_stats,
)
from pipeline import go, log_info, print_flops, test_model


ACTIONS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")


def parser_args():
    parser = argparse.ArgumentParser(
        description="Official PAMFN Base with optional ranking supervision"
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--feats", type=int, required=True, choices=(1, 2))
    parser.add_argument("--action", required=True, choices=ACTIONS)
    parser.add_argument("--multi_modality", action="store_true")
    parser.add_argument("--modality", default="V", choices=("V", "F", "A"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument(
        "--score_mode",
        choices=(
            "absolute", "global_delta", "progressive_mixed_delta",
            "progressive_multimodal_delta",
        ),
        default="absolute",
        help="reference-delta scoring; absolute preserves PAMFN",
    )
    parser.add_argument("--reference_delta_output_dir", default="")
    parser.add_argument(
        "--representation_pretrain",
        choices=("none", "temporal_masked_recovery", "cmsr"),
        default="none",
        help="training-only masked representation pretraining",
    )
    parser.add_argument("--cmsr_output_dir", default="")
    parser.add_argument("--cmsr_pretrain_checkpoint", default="")
    parser.add_argument("--cmsr_temporal_checkpoint", default="")
    parser.add_argument("--cmsr_pretrain_epochs", type=int, default=50)
    parser.add_argument("--cmsr_supervised_smoke", action="store_true")
    parser.add_argument("--cmsr_mechanism_audit", action="store_true")
    parser.add_argument("--cmsr_stage_a", action="store_true")
    parser.add_argument(
        "--cmsr_transfer_operation",
        choices=(
            "none", "replay", "frozen_probe",
            "recovery_retention", "gradient_conflict",
        ),
        default="none",
        help="diagnostic-only CMSR transfer audit; never enables Stage B",
    )
    parser.add_argument("--cmsr_transfer_output_dir", default="")
    parser.add_argument(
        "--cmsr_transfer_encoder_mode",
        choices=("base", "temporal_recovery", "cmsr"),
        default="base",
    )
    parser.add_argument("--cmsr_transfer_encoder_checkpoint", default="")
    parser.add_argument(
        "--cmsr_transfer_supervised_best_checkpoint", default=""
    )
    parser.add_argument(
        "--cmsr_transfer_supervised_final_checkpoint", default=""
    )
    parser.add_argument("--cmsr_transfer_historical_result", default="")
    parser.add_argument("--cmsr_transfer_audit_ids", default="")
    parser.add_argument("--cmsr_transfer_batches", type=int, default=20)
    parser.add_argument(
        "--cmsr_score_priority_operation",
        choices=("none", "fresh_reprobe", "material_audit", "stage_c"),
        default="none",
        help="isolated CMSR forgetting audit and score-priority ablation",
    )
    parser.add_argument("--cmsr_score_priority_output_dir", default="")
    parser.add_argument(
        "--cmsr_score_priority_mode",
        choices=("score_only", "joint", "pcgrad", "norm_cap", "spca"),
        default="joint",
    )
    parser.add_argument(
        "--cmsr_score_priority_steps", type=int, default=0,
        help="Stage-C smoke only; zero or exactly two optimizer steps",
    )
    parser.add_argument("--cmsr_score_priority_resume", action="store_true")
    parser.add_argument(
        "--ordered_cmsr_factorial",
        action="store_true",
        help=(
            "enable the RNG-isolated Base/Ordered/CMSR 2x2 experiment; "
            "valid only for Stage C score_only or norm_cap"
        ),
    )
    parser.add_argument(
        "--reference_smoke_steps", type=int, default=0,
        help="PMRDS smoke only; zero or exactly two optimizer steps",
    )
    parser.add_argument(
        "--reference_bank_root", default="reference_banks",
    )
    parser.add_argument(
        "--eval_protocol",
        choices=("legacy", "clean", "fulltrain_val_selected"),
        default="legacy",
    )
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--split_dir", default="splits")
    parser.add_argument("--clean_output_dir", default="")
    parser.add_argument(
        "--scorer_smoke_steps", type=int, default=0,
        help="smoke-only optimizer-step cap per epoch; zero disables",
    )
    parser.add_argument("--vsft_output_dir", default="")
    parser.add_argument(
        "--rubric_mode",
        choices=("none", "factor_aux", "factor_rule"),
        default="none",
        help="verified RG rubric auxiliary; default preserves PAMFN",
    )
    parser.add_argument(
        "--scorer_mode",
        choices=(
            "original", "segment_mean", "weighted_segment",
            "fusion_state",
        ),
        default="original",
        help="final temporal evidence scorer; default preserves PAMFN",
    )
    parser.add_argument(
        "--fstes_eval_mode",
        choices=(
            "full", "branch_off", "uniform_weight",
            "zero_fusion_state", "temporal_shuffle_state",
            "cross_video_shuffle_state",
        ),
        default="full",
        help="counterfactual modes are evaluation-only",
    )
    parser.add_argument(
        "--rubric_manifest",
        default="reports/rubric/data_manifest.json",
    )
    parser.add_argument(
        "--vsft_require_git_commit", action="store_true",
        help="reject formal VSFT runs when git commit is unavailable",
    )
    parser.add_argument(
        "--clean_resume", action="store_true",
        help="resume an interrupted Clean run from clean_output_dir/last.pt",
    )
    parser.add_argument(
        "--clean_selection",
        choices=("srcc_only", "collapse_guarded_srcc"),
        default="srcc_only",
        help=(
            "Clean checkpoint rule; default preserves Clean v1 exactly"
        ),
    )
    parser.add_argument(
        "--sequence_sampling",
        choices=("legacy",),
        default="legacy",
        help="official random-crop/full-test sequence behavior",
    )
    parser.add_argument("--ckpt_path", default="")
    parser.add_argument("--save_base_model", default="")
    parser.add_argument("--save_final_model", default="")
    parser.add_argument(
        "--shared_rank_weight",
        type=float,
        default=0.0,
        help=(
            "training-only pairwise ranking weight; zero exactly recovers "
            "the official PAMFN MSE objective"
        ),
    )
    parser.add_argument(
        "--shared_rank_margin",
        type=float,
        default=0.02,
        help="ignore pairs at or below this normalized label gap",
    )
    parser.add_argument(
        "--shared_rank_temperature",
        type=float,
        default=0.05,
        help="temperature of the logistic pairwise ranking loss",
    )
    parser.add_argument(
        "--shared_list_weight",
        type=float,
        default=0.0,
        help=(
            "training-only grouped ListMLE weight; zero exactly recovers "
            "the official PAMFN MSE objective"
        ),
    )
    parser.add_argument(
        "--shared_list_margin",
        type=float,
        default=0.02,
        help="merge near-tied labels within this normalized score range",
    )
    parser.add_argument(
        "--shared_list_temperature",
        type=float,
        default=0.05,
        help="temperature of the grouped ListMLE loss",
    )
    parser.add_argument(
        "--ordinal_grade_weight",
        type=float,
        default=0.0,
        help=(
            "training-only parameter-matched grade auxiliary "
            "head; zero preserves the official PAMFN objective"
        ),
    )
    parser.add_argument(
        "--ordinal_coral_weight",
        type=float,
        default=0.0,
        help="training-only CORAL ordinal auxiliary weight",
    )
    parser.add_argument(
        "--ordinal_prototype_weight",
        type=float,
        default=0.0,
        help=(
            "training-only ordered quality prototype weight; zero "
            "preserves the official PAMFN objective and state structure"
        ),
    )
    parser.add_argument(
        "--ordinal_prototype_dim",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--ordinal_num_grades",
        type=int,
        default=4,
        help="number of train-quantile quality grades",
    )
    parser.add_argument(
        "--ordinal_prototype_temperature",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--ordinal_prototype_order_margin",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--ordinal_prototype_order_scale",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--quality_aux_mode",
        choices=(
            "none", "grade_ce", "coral",
            "unordered_prototype", "ordered_prototype",
            "unordered_continuous", "ordered_continuous",
        ),
        default=None,
        help=(
            "unified auxiliary selector; omitted preserves all legacy "
            "weight flags exactly"
        ),
    )
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--print_flops", action="store_true")
    args = parser.parse_args()
    validate_args(parser, args)
    return args


def validate_args(parser, args):
    transfer_active = args.cmsr_transfer_operation != "none"
    score_priority_active = args.cmsr_score_priority_operation != "none"
    ordered_cmsr_factorial = bool(args.ordered_cmsr_factorial)
    valid_factorial_request = bool(
        ordered_cmsr_factorial
        and score_priority_active
        and args.cmsr_score_priority_operation == "stage_c"
        and args.cmsr_score_priority_mode in ("score_only", "norm_cap")
        and args.quality_aux_mode in ("none", "ordered_prototype")
    )
    if ordered_cmsr_factorial and not valid_factorial_request:
        parser.error(
            "--ordered_cmsr_factorial requires Stage C score_only/norm_cap "
            "with quality_aux_mode none/ordered_prototype"
        )
    if args.cmsr_score_priority_mode == "score_only" and not (
            valid_factorial_request):
        parser.error("score_only is reserved for --ordered_cmsr_factorial")
    cmsr_active = (
        args.representation_pretrain != "none"
        or args.cmsr_supervised_smoke
        or args.cmsr_mechanism_audit
        or args.cmsr_stage_a
        or transfer_active
        or score_priority_active
    )
    if cmsr_active:
        if not args.multi_modality:
            parser.error("CMSR requires --multi_modality")
        if args.eval_protocol != "legacy":
            parser.error("CMSR uses the Legacy protocol only")
        if args.score_mode != "absolute":
            parser.error("CMSR cannot be combined with reference scoring")
        if args.scorer_mode != "original" or args.rubric_mode != "none":
            parser.error("CMSR must be isolated from scorer/rubric modules")
        if (
                args.quality_aux_mode not in (None, "none")
                and not valid_factorial_request):
            parser.error("CMSR Stage A cannot use a quality auxiliary")
        forbidden_auxiliary = (
            args.shared_rank_weight,
            args.shared_list_weight,
            args.ordinal_grade_weight,
            args.ordinal_coral_weight,
        )
        if any(value > 0 for value in forbidden_auxiliary) or (
                args.ordinal_prototype_weight > 0
                and not valid_factorial_request):
            parser.error("CMSR must be isolated from auxiliary objectives")
    if transfer_active:
        if args.representation_pretrain != "none":
            parser.error(
                "CMSR transfer diagnostics use explicit checkpoints; "
                "keep --representation_pretrain none"
            )
        if not args.cmsr_transfer_output_dir:
            parser.error("CMSR transfer diagnostics require an output dir")
        if args.cmsr_transfer_operation in (
                "replay", "recovery_retention", "gradient_conflict") \
                and not args.cmsr_pretrain_checkpoint:
            parser.error("CMSR transfer diagnostic requires CMSR pretrain")
        if args.cmsr_transfer_operation == "replay" and (
                not args.cmsr_transfer_historical_result
                or not args.cmsr_transfer_supervised_best_checkpoint):
            parser.error(
                "CMSR replay requires historical result and best checkpoint"
            )
        if args.cmsr_transfer_operation == "frozen_probe" and (
                args.cmsr_transfer_encoder_mode != "base"
                and not args.cmsr_transfer_encoder_checkpoint):
            parser.error("non-base frozen probe requires encoder checkpoint")
        if args.cmsr_transfer_operation in (
                "recovery_retention", "gradient_conflict") and (
                not args.cmsr_transfer_supervised_best_checkpoint
                or not args.cmsr_transfer_supervised_final_checkpoint):
            parser.error(
                "retention/conflict require supervised best and final states"
            )
        if (
                args.cmsr_transfer_operation == "recovery_retention"
                and not args.cmsr_transfer_audit_ids):
            parser.error("recovery retention requires fixed audit IDs")
        if (
                args.cmsr_transfer_operation == "gradient_conflict"
                and args.cmsr_transfer_batches != 20):
            parser.error("gradient conflict diagnosis requires 20 batches")
    if score_priority_active:
        if args.representation_pretrain != "none":
            parser.error(
                "CMSR score-priority work uses an explicit pretrain checkpoint"
            )
        if not args.cmsr_score_priority_output_dir:
            parser.error("CMSR score-priority requires an output directory")
        if not args.cmsr_pretrain_checkpoint:
            parser.error("CMSR score-priority requires CMSR pretraining")
        if not args.cmsr_transfer_audit_ids:
            parser.error("CMSR score-priority requires fixed audit IDs")
        if args.cmsr_score_priority_operation in (
                "fresh_reprobe", "material_audit") and (
                not args.cmsr_transfer_supervised_best_checkpoint
                or not args.cmsr_transfer_supervised_final_checkpoint):
            parser.error(
                "CMSR diagnostic requires supervised best and final states"
            )
        if args.cmsr_score_priority_steps not in (0, 2):
            parser.error("CMSR score-priority smoke is exactly two steps")
        if (
                args.cmsr_score_priority_steps
                and args.cmsr_score_priority_operation != "stage_c"):
            parser.error("two-step limit is available only for Stage C")
        if (
                args.cmsr_score_priority_steps
                and args.epochs != 1):
            parser.error("CMSR Stage-C smoke requires --epochs 1")
        if (
                args.cmsr_score_priority_resume
                and args.cmsr_score_priority_operation != "stage_c"):
            parser.error("CMSR score-priority resume is Stage-C only")
    if args.cmsr_pretrain_epochs not in (1, 50):
        parser.error("--cmsr_pretrain_epochs must be 50, or 1 for smoke")
    if (
            args.cmsr_supervised_smoke
            and args.representation_pretrain != "none"
            and not args.cmsr_pretrain_checkpoint):
        parser.error("supervised CMSR smoke requires a pretrain checkpoint")
    if args.cmsr_mechanism_audit and (
            not args.cmsr_temporal_checkpoint
            or not args.cmsr_pretrain_checkpoint):
        parser.error(
            "CMSR mechanism audit requires temporal and CMSR checkpoints"
        )
    if (
            args.cmsr_stage_a
            and args.representation_pretrain != "none"
            and not args.cmsr_pretrain_checkpoint):
        parser.error("CMSR Stage A requires its pretraining checkpoint")
    if args.fstes_eval_mode != "full":
        raise RuntimeError(
            "FSTES counterfactual modes are evaluation-only; "
            "use tools/evaluate_fstes_mechanism.py"
        )
    if args.clean_resume and args.eval_protocol != "clean":
        parser.error("--clean_resume requires --eval_protocol clean")
    reference_run = (
        args.score_mode != "absolute"
        or bool(args.reference_delta_output_dir)
        or bool(args.reference_smoke_steps)
    )
    if reference_run:
        if not args.multi_modality:
            parser.error("reference-delta scoring requires --multi_modality")
        if args.eval_protocol != "legacy":
            parser.error("reference-delta scoring requires Legacy protocol")
        if args.scorer_mode != "original":
            parser.error("FSTES is frozen and cannot be combined with PMRDS")
        if args.rubric_mode != "none":
            parser.error("rubric supervision cannot be combined with PMRDS")
        if args.quality_aux_mode not in (None, "none"):
            parser.error("PMRDS Stage A cannot use a quality auxiliary")
        if any(value > 0 for value in (
                args.shared_rank_weight, args.shared_list_weight,
                args.ordinal_grade_weight, args.ordinal_coral_weight,
                args.ordinal_prototype_weight)):
            parser.error("PMRDS Stage A permits delta loss only")
    if args.reference_smoke_steps not in (0, 2):
        parser.error("--reference_smoke_steps must be zero or exactly two")
    if args.reference_smoke_steps and args.epochs != 1:
        parser.error("PMRDS smoke requires --epochs 1")
    if args.quality_aux_mode is not None:
        legacy_values = (
            args.ordinal_grade_weight,
            args.ordinal_coral_weight,
            args.ordinal_prototype_weight,
        )
        if any(value > 0 for value in legacy_values):
            parser.error(
                "--quality_aux_mode cannot be combined with explicit "
                "ordinal auxiliary weights"
            )
        if args.quality_aux_mode == "grade_ce":
            args.ordinal_grade_weight = 1e-4
        elif args.quality_aux_mode == "coral":
            args.ordinal_coral_weight = 1e-4
        elif args.quality_aux_mode in (
                "unordered_prototype", "ordered_prototype",
                "unordered_continuous", "ordered_continuous"):
            args.ordinal_prototype_weight = 1e-4
            args.ordinal_prototype_order_scale = (
                0.0 if args.quality_aux_mode in (
                    "unordered_prototype", "unordered_continuous"
                )
                else 0.1
            )
    args.ordinal_prototype_target_mode = (
        "continuous"
        if args.quality_aux_mode in (
            "unordered_continuous", "ordered_continuous"
        ) else "discrete"
    )
    if (
            args.clean_selection != "srcc_only"
            and args.eval_protocol != "clean"):
        parser.error("--clean_selection is only valid with clean protocol")
    if (
            args.ordinal_prototype_target_mode == "continuous"
            and args.eval_protocol != "clean"):
        parser.error("continuous prototype targets require clean protocol")
    if args.eval_protocol == "fulltrain_val_selected":
        allowed_modes = (
            "none", "unordered_prototype", "ordered_prototype"
        )
        if (
                args.rubric_mode == "none"
                and args.quality_aux_mode not in allowed_modes):
            parser.error(
                "VSFT requires --quality_aux_mode none, "
                "unordered_prototype, or ordered_prototype"
            )
        if args.rubric_mode != "none" and args.quality_aux_mode != "none":
            parser.error(
                "rubric VSFT requires --quality_aux_mode none"
            )
    if args.rubric_mode != "none":
        if args.action not in ("Ball", "Clubs", "Hoop", "Ribbon"):
            parser.error("rubric training is restricted to RG actions")
        if args.eval_protocol != "fulltrain_val_selected":
            parser.error("rubric training requires VSFT evaluation")
        if not args.multi_modality:
            parser.error("rubric training requires --multi_modality")
    if args.scorer_mode != "original":
        if not args.multi_modality:
            parser.error("temporal scorer requires --multi_modality")
        if args.eval_protocol != "clean":
            parser.error(
                "stage-A temporal scorer requires --eval_protocol clean"
            )
        if args.clean_selection != "collapse_guarded_srcc":
            parser.error(
                "stage-A temporal scorer requires collapse-guarded selection"
            )
        if args.rubric_mode != "none":
            parser.error("stage-A scorer cannot use rubric supervision")
        if any(value > 0 for value in (
                args.shared_rank_weight, args.shared_list_weight,
                args.ordinal_grade_weight, args.ordinal_coral_weight,
                args.ordinal_prototype_weight)):
            parser.error(
                "stage-A scorer must be isolated from auxiliary objectives"
            )
    if args.scorer_smoke_steps not in (0, 2):
        parser.error("--scorer_smoke_steps must be zero or exactly two")
    if args.scorer_smoke_steps and (
            args.eval_protocol != "clean" or args.epochs != 1):
        parser.error(
            "scorer smoke requires --eval_protocol clean --epochs 1"
        )
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 < args.val_ratio < 1:
        parser.error("--val_ratio must be between zero and one")
    for name, value in (
            ("--shared_rank_weight", args.shared_rank_weight),
            ("--shared_rank_margin", args.shared_rank_margin),
            ("--shared_list_weight", args.shared_list_weight),
            ("--shared_list_margin", args.shared_list_margin),
            ("--ordinal_grade_weight", args.ordinal_grade_weight),
            ("--ordinal_coral_weight", args.ordinal_coral_weight),
            ("--ordinal_prototype_weight",
             args.ordinal_prototype_weight),
            ("--ordinal_prototype_order_margin",
             args.ordinal_prototype_order_margin),
            ("--ordinal_prototype_order_scale",
             args.ordinal_prototype_order_scale)):
        if not math.isfinite(value) or value < 0:
            parser.error(f"{name} must be finite and non-negative")
    if args.ordinal_prototype_dim < 1:
        parser.error("--ordinal_prototype_dim must be positive")
    if args.ordinal_num_grades < 2:
        parser.error("--ordinal_num_grades must be at least 2")
    if (
            not math.isfinite(args.shared_rank_temperature)
            or args.shared_rank_temperature <= 0):
        parser.error(
            "--shared_rank_temperature must be finite and positive"
        )
    if (
            not math.isfinite(args.shared_list_temperature)
            or args.shared_list_temperature <= 0):
        parser.error(
            "--shared_list_temperature must be finite and positive"
        )
    if (
            not math.isfinite(args.ordinal_prototype_temperature)
            or args.ordinal_prototype_temperature <= 0):
        parser.error(
            "--ordinal_prototype_temperature must be finite and positive"
        )
    active_objectives = sum(
        value > 0
        for value in (
            args.shared_rank_weight,
            args.shared_list_weight,
            args.ordinal_grade_weight,
            args.ordinal_coral_weight,
            args.ordinal_prototype_weight,
        )
    )
    active_objectives += int(args.rubric_mode != "none")
    if active_objectives > 1:
        parser.error(
            "pairwise, List-wise, grade-head, CORAL, prototype, and rubric "
            "supervision are mutually exclusive"
        )
    if (
            active_objectives > 0
            and not args.multi_modality):
        parser.error(
            "auxiliary supervision requires --multi_modality"
        )
    if args.test and args.print_flops:
        parser.error("--test and --print_flops are mutually exclusive")
    if args.eval_protocol in ("clean", "fulltrain_val_selected") and args.test:
        parser.error(
            "the selected protocol owns its one-shot final test; "
            "do not use --test"
        )


def load_config(action, feats):
    if action in ("Ball", "Clubs", "Hoop", "Ribbon"):
        if feats == 1:
            import configs.RG_feats1 as config
        else:
            import configs.RG_feats2 as config
    else:
        if feats == 1:
            import configs.FISV_feats1 as config
        else:
            import configs.FISV_feats2 as config
    return config


def build_configs(args, config):
    current = (
        config.multi_modality
        if args.multi_modality
        else config.single_modality
    )
    epoch_num = (
        current["epoch"][args.action]
        if args.epochs is None else args.epochs
    )
    dataset_config = {
        "dataset_name": args.action,
        "feat_dir": args.feat_dir,
        "rgb_feat": config.features["V"],
        "flow_feat": config.features["F"],
        "audio_feat": config.features["A"],
        "batch_size": current["batch_size"],
        "num_workers": current["num_workers"],
        "return_rubric_labels": args.rubric_mode != "none",
        "return_valid_mask": args.scorer_mode != "original",
    }

    if args.multi_modality:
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
                "dataset_name": args.action,
                "shared_rank_weight": args.shared_rank_weight,
                "shared_rank_margin": args.shared_rank_margin,
                "shared_rank_temperature":
                    args.shared_rank_temperature,
                "shared_list_weight": args.shared_list_weight,
                "shared_list_margin": args.shared_list_margin,
                "shared_list_temperature":
                    args.shared_list_temperature,
                "ordinal_grade_weight":
                    args.ordinal_grade_weight,
                "ordinal_coral_weight":
                    args.ordinal_coral_weight,
                "ordinal_prototype_weight":
                    args.ordinal_prototype_weight,
                "ordinal_quality_thresholds": (
                    getattr(args, "clean_thresholds", None)
                    or get_train_quality_thresholds(
                        args.action, args.ordinal_num_grades
                    )
                    if (
                        args.ordinal_grade_weight > 0
                        or args.ordinal_coral_weight > 0
                        or args.ordinal_prototype_weight > 0
                    ) else ()
                ),
                "ordinal_num_grades":
                    args.ordinal_num_grades,
                "ordinal_prototype_dim":
                    args.ordinal_prototype_dim,
                "ordinal_prototype_temperature":
                    args.ordinal_prototype_temperature,
                "ordinal_prototype_order_margin":
                    args.ordinal_prototype_order_margin,
                "ordinal_prototype_order_scale":
                    args.ordinal_prototype_order_scale,
                "ordinal_prototype_target_mode":
                    args.ordinal_prototype_target_mode,
                "ordinal_grade_centers": tuple(
                    getattr(args, "clean_grade_centers", ())
                ),
                "rubric_mode": args.rubric_mode,
                "rubric_factor_names": tuple(
                    getattr(args, "rubric_factor_names", ())
                ),
                "rubric_normalization_stats": getattr(
                    args, "rubric_normalization_stats", None
                ),
                "rubric_factor_weight": 0.1,
                "rubric_rule_weight": 0.1,
                "rubric_rule_available": bool(
                    getattr(args, "rubric_rule_available", False)
                ),
                "rubric_verified_rule": str(
                    getattr(args, "rubric_verified_rule", "")
                ),
                "rubric_total_scale": 25.0,
                "rubric_label_schema_hash": str(
                    getattr(args, "rubric_label_schema_hash", "")
                ),
                "rubric_dataset_label_file_hash": dict(
                    getattr(
                        args, "rubric_dataset_label_file_hash", {}
                    )
                ),
                "scorer_mode": args.scorer_mode,
                "scorer_hidden_dim": 64,
            },
        }
    else:
        model_config = {
            "model_name": "pamfn_base",
            "model_conf": {
                "in_dim": current["in_dim"][args.modality],
                "model_dim": current["model_dim"],
                "drop_rate": current["drop_rate"],
                "modality": args.modality,
            },
        }

    optimizer_config = {
        "optim": current["optim"],
        "lr": current["lr"],
        "weight_decay": current["weight_decay"],
        "reduce_fc_lr": current["reduce_fc_lr"],
    }
    scheduler_config = {
        "scheduler": current["lr_scheduler"],
        "epoch_num": epoch_num,
        "scheduler_steps": current["epoch"],
        "lr_min": current["lr_min"],
        "warmup_lr_init": current["warmup_lr_init"],
        "decay_rate": 0.1,
    }
    return (
        current,
        epoch_num,
        dataset_config,
        model_config,
        optimizer_config,
        scheduler_config,
    )


def log_configuration(log_func, args, epoch_num):
    log_func(
        f"Run: action={args.action} feats={args.feats} "
        f"seed={args.seed} epochs={epoch_num}"
    )
    if (
            args.representation_pretrain != "none"
            or args.cmsr_supervised_smoke):
        log_func(
            "Representation pretraining: mode={} epochs={} mask_ratio=0.25 "
            "decoder_hidden=256 supervised_smoke={}".format(
                args.representation_pretrain,
                args.cmsr_pretrain_epochs,
                args.cmsr_supervised_smoke,
            )
        )
    if args.eval_protocol == "legacy":
        log_func(
            "Evaluation protocol: official full train/test; original "
            "legacy crop and DataLoader RNG; test every epoch"
        )
        if args.score_mode != "absolute" or args.reference_delta_output_dir:
            log_func(
                "Reference scoring: mode={}; objective={}; "
                "pair=deterministic in-batch derangement; references="
                "train-only percentiles 20/50/80".format(
                    args.score_mode,
                    "official PAMFN MSE" if args.score_mode == "absolute"
                    else "delta MSE only",
                )
            )
    elif args.eval_protocol == "clean":
        selection = (
            "validation SRCC"
            if args.clean_selection == "srcc_only" else
            "frozen score-collapse guard, then validation SRCC"
        )
        log_func(
            "Evaluation protocol: clean official-train split; select by "
            f"{selection}; test exactly once after training"
        )
    else:
        log_func(
            "Evaluation protocol: VSFT development selects optimizer-step "
            "budget; reinitialize on full official train; test exactly once"
        )
    if args.scorer_mode != "original":
        log_func(
            "Scorer Development Protocol: official train 80/20; "
            "collapse-guarded validation SRCC; test once; "
            "scorer_mode={}; hidden_dim=64; beta_init=0.1; "
            "objective=official MSE only".format(args.scorer_mode)
        )
    if args.rubric_mode != "none":
        rule = (
            " + 0.1*verified rule reconstruction"
            if args.rubric_mode == "factor_rule" else ""
        )
        log_func(
            "Training objective: official MSE + 0.1*mean real-factor "
            f"MSE{rule}; rubric_mode={args.rubric_mode}; "
            "factors=difficulty,execution,penalty"
        )
        log_func(
            "Rubric normalization (training IDs only): "
            + json.dumps(
                args.rubric_normalization_stats, sort_keys=True
            )
        )
    elif args.shared_rank_weight > 0:
        log_func(
            "Training objective: official MSE + "
            f"{args.shared_rank_weight:g}*pairwise logistic; "
            f"label_gap>{args.shared_rank_margin:g}; "
            f"temperature={args.shared_rank_temperature:g}"
        )
    elif args.shared_list_weight > 0:
        log_func(
            "Training objective: official MSE + "
            f"{args.shared_list_weight:g}*grouped ListMLE; "
            f"tie_range<={args.shared_list_margin:g}; "
            f"temperature={args.shared_list_temperature:g}"
        )
    elif args.ordinal_grade_weight > 0:
        thresholds = _active_thresholds(args)
        grade_head_name = (
            "four-grade head"
            if args.ordinal_num_grades == 4
            else "grade head"
        )
        log_func(
            "Training objective: official MSE + "
            f"{args.ordinal_grade_weight:g}*{grade_head_name}; "
            f"grades={args.ordinal_num_grades}; "
            f"dim={args.ordinal_prototype_dim}; "
            "adjacent_soft_target=0.1"
        )
        log_func(
            "Train-only quality quantiles: "
            + ", ".join(f"{value:.6f}" for value in thresholds)
        )
    elif args.ordinal_coral_weight > 0:
        thresholds = _active_thresholds(args)
        log_func(
            "Training objective: official MSE + "
            f"{args.ordinal_coral_weight:g}*CORAL; "
            f"grades={args.ordinal_num_grades}; "
            f"dim={args.ordinal_prototype_dim}"
        )
        log_func(
            "Train-only quality quantiles: "
            + ", ".join(f"{value:.6f}" for value in thresholds)
        )
    elif args.ordinal_prototype_weight > 0:
        thresholds = _active_thresholds(args)
        log_func(
            "Training objective: official MSE + "
            f"{args.ordinal_prototype_weight:g}*ordinal prototypes; "
            f"grades={args.ordinal_num_grades}; "
            f"dim={args.ordinal_prototype_dim}; "
            f"temperature={args.ordinal_prototype_temperature:g}; "
            f"order_margin={args.ordinal_prototype_order_margin:g}; "
            f"order_scale={args.ordinal_prototype_order_scale:g}; "
            f"target={args.ordinal_prototype_target_mode}"
        )
        log_func(
            "Train-only quality quantiles: "
            + ", ".join(f"{value:.6f}" for value in thresholds)
        )
        if args.ordinal_prototype_target_mode == "continuous":
            log_func(
                "Train-subset grade centers: "
                + ", ".join(
                    f"{value:.6f}"
                    for value in args.clean_grade_centers
                )
            )
    else:
        log_func("Training objective: official PAMFN MSE")


def _active_thresholds(args):
    return tuple(
        getattr(args, "clean_thresholds", None)
        or get_train_quality_thresholds(
            args.action, args.ordinal_num_grades
        )
    )


def _load_verified_rubric_manifest(args, split):
    with open(args.rubric_manifest, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("decision") != "RUBRIC_DATA_PASS":
        raise RuntimeError("rubric audit did not pass; training is forbidden")
    factors = tuple(manifest.get("factor_names", ()))
    if factors != tuple(RG_RUBRIC_FACTORS):
        raise RuntimeError("rubric manifest factor schema mismatch")
    rule_available = bool(manifest.get("rule_available", False))
    verified_rule = str(manifest.get("verified_rule", ""))
    if args.rubric_mode == "factor_rule" and not rule_available:
        raise RuntimeError("factor_rule requested without verified rule")
    args.rubric_factor_names = factors
    args.rubric_rule_available = rule_available
    args.rubric_verified_rule = verified_rule
    args.rubric_label_schema_hash = str(
        manifest.get("label_schema_hash", "")
    )
    args.rubric_dataset_label_file_hash = dict(
        manifest.get("dataset_label_file_hash", {})
    )
    for key, path in (
            ("rg_train", os.path.join("data", "RG", "train.txt")),
            ("rg_test", os.path.join("data", "RG", "test.txt"))):
        with open(path, "rb") as handle:
            actual_hash = hashlib.sha256(handle.read()).hexdigest()
        if args.rubric_dataset_label_file_hash.get(key) != actual_hash:
            raise RuntimeError(
                "rubric label file changed after audit: " + path
            )
    args.rubric_normalization_stats = rubric_normalization_stats(
        args.action, split["train_ids"]
    )


def main():
    args = parser_args()
    if args.gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = load_config(args.action, args.feats)
    split = None
    split_path = ""
    if args.eval_protocol in ("clean", "fulltrain_val_selected"):
        split, split_path = load_or_create_clean_split(
            args.action,
            split_dir=args.split_dir,
            val_ratio=args.val_ratio,
            split_seed=args.split_seed,
            num_grades=args.ordinal_num_grades,
        )
        args.clean_thresholds = tuple(split["thresholds"])
        if args.ordinal_prototype_target_mode == "continuous":
            args.clean_grade_centers = clean_train_grade_centers(
                args.action, split
            )
    if args.rubric_mode != "none":
        _load_verified_rubric_manifest(args, split)
    (
        current,
        epoch_num,
        dataset_config,
        model_config,
        optimizer_config,
        scheduler_config,
    ) = build_configs(args, config)
    log_func = partial(log_info, logger=None, print_log=True)
    log_configuration(log_func, args, epoch_num)
    if split_path:
        log_func(f"Clean split: {split_path}")

    if args.print_flops:
        macs, params = print_flops(model_config)
        print(macs)
        print(params)
        return

    if args.test:
        checkpoint = args.ckpt_path or os.path.join(
            current["ckpt_dir"],
            f"{args.action}_multimodal.pth",
        )
        test_model(
            model_kwargs=model_config,
            dataset_kwargs=dataset_config,
            ckpt_path=checkpoint,
            log_func=log_func,
            seed=args.seed,
        )
        return

    if args.cmsr_transfer_operation != "none":
        from pipeline_cmsr_transfer import (
            go_cmsr_diagnostic_replay,
            go_cmsr_frozen_score_probe,
            go_cmsr_gradient_conflict,
            go_cmsr_recovery_retention,
        )

        operation = args.cmsr_transfer_operation
        common = {
            "model_config": model_config,
            "dataset_config": dataset_config,
            "output_dir": args.cmsr_transfer_output_dir,
            "seed": args.seed,
            "log_func": log_func,
        }
        if operation == "replay":
            result = go_cmsr_diagnostic_replay(
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                epoch_num=epoch_num,
                pretrain_checkpoint=args.cmsr_pretrain_checkpoint,
                historical_result=args.cmsr_transfer_historical_result,
                historical_best_checkpoint=(
                    args.cmsr_transfer_supervised_best_checkpoint
                ),
                save_moniter=current["save_moniter"],
                clip_grad=current["clip_grad"],
                **common,
            )
            print(
                "CMSR transfer replay: task={} exact={}".format(
                    result["task"], result["exact_replay"]
                )
            )
            return
        if operation == "frozen_probe":
            result = go_cmsr_frozen_score_probe(
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                epoch_num=epoch_num,
                encoder_mode=args.cmsr_transfer_encoder_mode,
                encoder_checkpoint=args.cmsr_transfer_encoder_checkpoint,
                save_moniter=current["save_moniter"],
                clip_grad=current["clip_grad"],
                **common,
            )
            print(
                "CMSR frozen probe: task={} mode={} best={:.4f}".format(
                    result["task"], result["encoder_mode"],
                    result["best_coef"] / 100.0,
                )
            )
            return
        if operation == "recovery_retention":
            go_cmsr_recovery_retention(
                pretrain_checkpoint=args.cmsr_pretrain_checkpoint,
                supervised_best_checkpoint=(
                    args.cmsr_transfer_supervised_best_checkpoint
                ),
                supervised_final_checkpoint=(
                    args.cmsr_transfer_supervised_final_checkpoint
                ),
                audit_ids=args.cmsr_transfer_audit_ids,
                **common,
            )
            return
        go_cmsr_gradient_conflict(
            pretrain_checkpoint=args.cmsr_pretrain_checkpoint,
            supervised_best_checkpoint=(
                args.cmsr_transfer_supervised_best_checkpoint
            ),
            supervised_final_checkpoint=(
                args.cmsr_transfer_supervised_final_checkpoint
            ),
            batch_count=args.cmsr_transfer_batches,
            **common,
        )
        return

    if args.cmsr_score_priority_operation != "none":
        from pipeline_cmsr_score_priority import (
            go_cmsr_score_priority_stage_c,
            go_fresh_decoder_reprobe,
            go_material_conflict_audit,
        )

        operation = args.cmsr_score_priority_operation
        common = {
            "model_config": model_config,
            "dataset_config": dataset_config,
            "output_dir": args.cmsr_score_priority_output_dir,
            "pretrain_checkpoint": args.cmsr_pretrain_checkpoint,
            "seed": args.seed,
            "log_func": log_func,
        }
        if operation == "fresh_reprobe":
            go_fresh_decoder_reprobe(
                optimizer_config=optimizer_config,
                supervised_best_checkpoint=(
                    args.cmsr_transfer_supervised_best_checkpoint
                ),
                supervised_final_checkpoint=(
                    args.cmsr_transfer_supervised_final_checkpoint
                ),
                **common,
            )
            return
        if operation == "material_audit":
            go_material_conflict_audit(
                supervised_best_checkpoint=(
                    args.cmsr_transfer_supervised_best_checkpoint
                ),
                supervised_final_checkpoint=(
                    args.cmsr_transfer_supervised_final_checkpoint
                ),
                batch_count=args.cmsr_transfer_batches,
                **common,
            )
            return
        go_cmsr_score_priority_stage_c(
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            epoch_num=epoch_num,
            mode=args.cmsr_score_priority_mode,
            audit_ids=args.cmsr_transfer_audit_ids,
            clip_grad=current["clip_grad"],
            max_optimizer_steps=args.cmsr_score_priority_steps,
            resume=args.cmsr_score_priority_resume,
            factorial=args.ordered_cmsr_factorial,
            **common,
        )
        return

    if (
            args.representation_pretrain != "none"
            or args.cmsr_supervised_smoke
            or args.cmsr_mechanism_audit
            or args.cmsr_stage_a):
        from pipeline_cmsr import (
            go_cmsr_mechanism_audit,
            go_cmsr_pretrain,
            go_cmsr_stage_a,
            go_cmsr_supervised_smoke,
        )

        output_dir = args.cmsr_output_dir or os.path.join(
            "results", "cmsr", args.action,
            "{}_seed{}".format(args.representation_pretrain, args.seed),
        )
        if args.cmsr_stage_a:
            result = go_cmsr_stage_a(
                model_config=model_config,
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                dataset_config=dataset_config,
                epoch_num=epoch_num,
                mode=args.representation_pretrain,
                output_dir=output_dir,
                seed=args.seed,
                pretrain_checkpoint=args.cmsr_pretrain_checkpoint,
                save_moniter=current["save_moniter"],
                clip_grad=current["clip_grad"],
                log_func=log_func,
            )
            print(
                "CMSR Stage A final: mode={} best_coef={:.4f} "
                "best_avg={:.4f}".format(
                    args.representation_pretrain,
                    result["best_coef"] / 100,
                    result["best_avg_coef"] / 100,
                )
            )
            return
        if args.cmsr_mechanism_audit:
            result = go_cmsr_mechanism_audit(
                model_config=model_config,
                dataset_config=dataset_config,
                temporal_checkpoint=args.cmsr_temporal_checkpoint,
                cmsr_checkpoint=args.cmsr_pretrain_checkpoint,
                output_dir=output_dir,
                seed=args.seed,
                log_func=log_func,
            )
            print(
                "CMSR mechanism task complete: {}".format(result["task"])
            )
            return
        if args.cmsr_supervised_smoke:
            result = go_cmsr_supervised_smoke(
                model_config=model_config,
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                dataset_config=dataset_config,
                mode=args.representation_pretrain,
                output_dir=output_dir,
                seed=args.seed,
                pretrain_checkpoint=args.cmsr_pretrain_checkpoint,
                log_func=log_func,
            )
            print(
                "CMSR supervised smoke: mode={} coef={:.4f} loss={:.6f}"
                .format(
                    args.representation_pretrain,
                    result["test_coef"] / 100,
                    result["test_loss_x100"] / 100,
                )
            )
            return
        result = go_cmsr_pretrain(
            model_config=model_config,
            optimizer_config=optimizer_config,
            dataset_config=dataset_config,
            mode=args.representation_pretrain,
            output_dir=output_dir,
            seed=args.seed,
            pretrain_epochs=args.cmsr_pretrain_epochs,
            log_func=log_func,
        )
        print("CMSR pretrain final: {}".format(result["checkpoint"]))
        return

    if args.eval_protocol == "legacy":
        if (
                args.score_mode != "absolute"
                or args.reference_delta_output_dir
                or args.reference_smoke_steps):
            from pipeline_reference_delta import go_reference_delta

            output_dir = args.reference_delta_output_dir or os.path.join(
                "results", "reference_delta_stage_a", args.action,
                "{}_seed{}".format(args.score_mode, args.seed),
            )
            result = go_reference_delta(
                model_config=model_config,
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                dataset_config=dataset_config,
                epoch_num=epoch_num,
                score_mode=args.score_mode,
                output_dir=output_dir,
                seed=args.seed,
                max_optimizer_steps_per_epoch=(
                    args.reference_smoke_steps or None
                ),
                log_func=log_func,
                reference_bank_root=args.reference_bank_root,
            )
            print(
                "Reference final: best_coef={:.4f} best_avg={:.4f} "
                "mse_at_best={:.6f}".format(
                    result["best_coef"] / 100,
                    result["best_avg_coef"] / 100,
                    result["same_checkpoint"]["mse"],
                )
            )
            return
        results = go(
            model_config,
            optimizer_config,
            scheduler_config,
            dataset_config,
            epoch_num,
            save_base_model=args.save_base_model,
            save_moniter=current["save_moniter"],
            save_final_model=args.save_final_model,
            log_func=log_func,
            seed=args.seed,
            clip_grad=current["clip_grad"],
        )
        print("%.4f\t%.4f\t%.4f\t%.4f" % results[:4])
        return

    mode_name = (
        args.scorer_mode
        if args.scorer_mode != "original" else
        args.rubric_mode
        if args.rubric_mode != "none"
        else (args.quality_aux_mode or "legacy_flags")
    )
    if args.eval_protocol == "fulltrain_val_selected":
        from pipeline_vsft import go_vsft

        output_dir = args.vsft_output_dir or os.path.join(
            "results", "vsft_seed0", args.action,
            f"{mode_name}_seed{args.seed}",
        )
        method_name = (
            "base" if mode_name == "none" else
            "factor_aux" if mode_name == "factor_aux" else
            "factor_rule" if mode_name == "factor_rule" else
            "unordered" if mode_name == "unordered_prototype" else
            "ordered"
        )
        fulltrain_model_config = copy.deepcopy(model_config)
        fulltrain_model_config["model_conf"][
            "ordinal_quality_thresholds"
        ] = (
            get_train_quality_thresholds(
                args.action, args.ordinal_num_grades
            )
            if args.ordinal_prototype_weight > 0 else ()
        )
        if args.rubric_mode != "none":
            fulltrain_model_config["model_conf"][
                "rubric_normalization_stats"
            ] = rubric_normalization_stats(args.action)
        full_config = {
            "arguments": vars(args),
            "dataset_config": dataset_config,
            "development_model_config": model_config,
            "fulltrain_model_config": fulltrain_model_config,
            "optimizer_config": optimizer_config,
            "scheduler_config": scheduler_config,
        }
        result = go_vsft(
            development_model_config=model_config,
            fulltrain_model_config=fulltrain_model_config,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            dataset_config=dataset_config,
            original_epochs=epoch_num,
            split=split,
            output_dir=output_dir,
            seed=args.seed,
            split_seed=args.split_seed,
            clip_grad=current["clip_grad"],
            full_config=full_config,
            log_func=log_func,
            method=method_name,
            require_git_commit=args.vsft_require_git_commit,
        )
        if result.get("status") == "development_selection_failed":
            print("VSFT final: development_selection_failed")
            return
        print(
            "VSFT final: selected_steps={} test_coef={:.4f} "
            "test_mse={:.6f}".format(
                result["selected_optimizer_steps"],
                result["final_test"]["srcc"],
                result["final_test"]["mse"],
            )
        )
        return

    from pipeline_clean import go_clean

    output_dir = args.clean_output_dir or os.path.join(
        "results", "clean_protocol", args.action,
        f"{mode_name}_seed{args.seed}",
    )
    method_name = (
        args.scorer_mode if args.scorer_mode != "original" else
        "base" if mode_name == "none" else
        "unordered" if mode_name == "unordered_prototype" else
        "ordered" if mode_name == "ordered_prototype" else
        mode_name
    )
    result = go_clean(
        model_config=model_config,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
        dataset_config=dataset_config,
        epoch_num=epoch_num,
        split=split,
        output_dir=output_dir,
        seed=args.seed,
        split_seed=args.split_seed,
        clip_grad=current["clip_grad"],
        full_config={
            "arguments": {
                **vars(args),
                # Runtime recovery state is not an experiment setting.
                "clean_resume": False,
            },
            "dataset_config": dataset_config,
            "model_config": model_config,
            "optimizer_config": optimizer_config,
            "scheduler_config": scheduler_config,
        },
        log_func=log_func,
        method=method_name,
        fairness_trace_path=os.path.join(
            "fairness_traces", args.action,
            f"seed_{args.seed}",
            method_name + ".json",
        ),
        resume=args.clean_resume,
        selection_protocol=args.clean_selection,
        max_optimizer_steps_per_epoch=(
            args.scorer_smoke_steps or None
        ),
    )
    if result.get("status") == "run_failed_by_score_collapse":
        print("clean final: run_failed_by_score_collapse")
        return
    print(
        "clean final: validation_coef={:.4f} test_coef={:.4f} "
        "test_mse={:.6f}".format(
            result["best_validation_coef"] / 100,
            result["final_test"]["srcc"],
            result["final_test"]["mse"],
        )
    )


if __name__ == "__main__":
    main()
