import json
import tempfile
import unittest
from pathlib import Path

from pipeline_fixed_budget import (
    DIAGNOSTIC_LABEL,
    frozen_training_config,
    original_budget_record,
    validate_formal_checkpoint,
)
from tools.audit_mtl_aqa import audit
from tools.check_fixed_budget_fairness import compare
from tools.summarize_rubric_fixed_budget import paired_bootstrap


def formal_config(task="Ball", method="factor_aux"):
    mode = "none" if method == "base" else "factor_aux"
    return {
        "arguments": {
            "action": task, "feats": 2, "multi_modality": True,
            "seed": 0, "feat_dir": "./data/features",
            "sequence_sampling": "legacy", "quality_aux_mode": "none",
            "rubric_mode": mode, "rubric_manifest": "manifest.json",
            "shared_rank_weight": 0.0, "shared_list_weight": 0.0,
            "ordinal_grade_weight": 0.0, "ordinal_coral_weight": 0.0,
            "ordinal_prototype_weight": 0.0,
        },
        "dataset_config": {
            "dataset_name": task, "batch_size": 32,
            "return_rubric_labels": method == "factor_aux",
        },
        "fulltrain_model_config": {
            "model_name": "pamfn_final",
            "model_conf": {
                "dataset_name": task, "rubric_mode": mode,
                "rubric_factor_names": (
                    "difficulty", "execution", "penalty"
                ) if method == "factor_aux" else (),
                "rubric_factor_weight": 0.1,
                "rubric_normalization_stats": (
                    {"difficulty": {"min": 0, "max": 1}}
                    if method == "factor_aux" else None
                ),
            },
        },
        "optimizer_config": {
            "optim": "AdamW", "lr": 8e-4,
            "weight_decay": 1e-4, "reduce_fc_lr": False,
        },
        "scheduler_config": {
            "scheduler": "none", "epoch_num": 500,
            "scheduler_steps": {"Ball": 500},
        },
    }


class FixedBudgetDiagnosticTests(unittest.TestCase):
    def test_original_budget_is_computed_from_config_and_data(self):
        value = original_budget_record("Ball")
        self.assertEqual(value["original_full_epochs"], 500)
        self.assertEqual(value["official_train_samples"], 200)
        self.assertEqual(value["steps_per_epoch"], 7)
        self.assertEqual(value["fixed_optimizer_budget"], 3500)
        self.assertGreater(value["config_source_line"], 0)

    def test_formal_config_hash_ignores_only_protocol_mechanism(self):
        config = formal_config()
        payload = {
            "task": "Ball", "seed": 0, "phase": "fulltrain",
            "config": config,
        }
        budget = original_budget_record("Ball")
        result = validate_formal_checkpoint(
            payload, "Ball", "factor_aux", budget
        )
        self.assertTrue(result["passed"], result["mismatches"])
        self.assertEqual(
            result["formal_rubric_config_hash"],
            __import__("utils.reproducibility", fromlist=["canonical_hash"])
            .canonical_hash(frozen_training_config(config)),
        )

    def test_config_mismatch_is_explicit(self):
        config = formal_config()
        config["optimizer_config"].pop("lr")
        payload = {
            "task": "Ball", "seed": 0, "phase": "fulltrain",
            "config": config,
        }
        result = validate_formal_checkpoint(
            payload, "Ball", "factor_aux", original_budget_record("Ball")
        )
        self.assertFalse(result["passed"])
        self.assertIn("optimizer.lr", result["mismatches"])

    def test_fairness_comparison_checks_exact_traces(self):
        trace = {
            name: "same" for name in (
                "official_full_train_ids_hash", "fulltrain_sample_order_hash",
                "fulltrain_crop_trace_hash", "sampler_seed", "crop_seed",
                "initialization_seed", "initial_pamfn_state_hash",
                "initial_score_head_hash", "modality_checkpoint_hashes",
                "optimizer_config_hash", "scheduler_config_hash",
            )
        }
        integrity = {
            "validation_evaluations": 0,
            "test_evaluations_during_training": 0,
            "test_evaluations_after_reload": 1,
            "optimizer_step_budget_exact": True,
            "checkpoint_reload_exact": True,
            "formal_config_hash_match": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method in ("base", "factor_aux"):
                target = root / "Ball" / method
                target.mkdir(parents=True)
                (target / "fairness_trace.json").write_text(
                    json.dumps(trace), encoding="utf-8"
                )
                (target / "protocol_integrity.json").write_text(
                    json.dumps(integrity), encoding="utf-8"
                )
            self.assertTrue(compare(root, "Ball")["passed"])

    def test_bootstrap_is_deterministic(self):
        values = {}
        for task in ("Ball", "Clubs", "Hoop", "Ribbon"):
            target = [0.0, 0.2, 0.4, 0.6, 0.8]
            for method, prediction in (
                ("base", [0.0, 0.3, 0.2, 0.7, 0.8]),
                ("factor_aux", [0.0, 0.2, 0.4, 0.6, 0.8]),
            ):
                values[(task, method)] = {
                    "ids": [str(i) for i in range(5)],
                    "target": __import__("numpy").asarray(target),
                    "prediction": __import__("numpy").asarray(prediction),
                }
        first = paired_bootstrap(values, 20, 7)
        second = paired_bootstrap(values, 20, 7)
        self.assertEqual(first, second)

    def test_mtl_aqa_missing_data_is_reportable(self):
        with tempfile.TemporaryDirectory() as directory:
            matches, inspected = audit(Path(directory))
        self.assertEqual(matches, [])
        self.assertEqual(inspected, [])

    def test_protocol_label_is_frozen(self):
        self.assertEqual(
            DIAGNOSTIC_LABEL, "FIXED_BUDGET_POSTHOC_DIAGNOSTIC"
        )


if __name__ == "__main__":
    unittest.main()
