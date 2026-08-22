import json
import unittest
from unittest import mock

import torch

from datasets import (
    RG_RUBRIC_FACTORS,
    read_rg_rubric_labels,
    rubric_normalization_stats,
)
from models.pamfn import BaseModel, PAMFN
from models.rubric_auxiliary import RubricAuxiliary
from pipeline_clean import _pamfn_parameter
from pipeline_vsft import _phase_checkpoint_payload
from tools.summarize_rubric_seed0 import factor_gate, rule_gate
from utils.reproducibility import state_dict_sha256


STATS = {
    "difficulty": {"min": 1.0, "max": 5.0},
    "execution": {"min": 2.0, "max": 10.0},
    "penalty": {"min": 0.0, "max": 2.0},
}


def small_pamfn(**overrides):
    def load_branch(path):
        modality = "V" if "_rgb_" in path else (
            "F" if "_flow_" in path else "A"
        )
        return BaseModel(8, 4, 0.0, modality=modality)

    config = dict(
        model_dim=4, fc_drop=0.0, fc_r=1, feat_drop=0.0,
        K=2, ms_heads=1, cm_heads=1, ckpt_dir="unused",
        rgb_ckpt_name="rgb", flow_ckpt_name="flow",
        audio_ckpt_name="audio", dataset_name="Ball",
    )
    config.update(overrides)
    with mock.patch("models.pamfn._torch_load", side_effect=load_branch):
        return PAMFN(**config)


class RubricFactorTests(unittest.TestCase):
    @staticmethod
    def _summary_results():
        results = {}
        factors = {
            "difficulty": {"srcc": 0.4},
            "execution": {"srcc": 0.3},
        }
        for task in ("Ball", "Clubs", "Hoop", "Ribbon"):
            results[(task, "base")] = {
                "final_test": {"srcc": 0.70, "mse": 0.01,
                               "score_collapse": False}
            }
            results[(task, "factor_aux")] = {
                "final_test": {
                    "srcc": 0.71, "mse": 0.01,
                    "score_collapse": False,
                    "rubric": {
                        "factor_metrics": factors,
                        "rule": {"reconstructed_total_mse": 0.02},
                    },
                }
            }
            results[(task, "factor_rule")] = {
                "final_test": {
                    "srcc": 0.713, "mse": 0.01,
                    "score_collapse": False,
                    "rubric": {
                        "factor_metrics": factors,
                        "rule": {"reconstructed_total_mse": 0.01},
                    },
                }
            }
        return results

    def test_gate_reports_are_json_serializable(self):
        results = self._summary_results()
        json.dumps(factor_gate(results))
        json.dumps(rule_gate(results))

    def test_real_rg_schema_and_verified_rule(self):
        rows = read_rg_rubric_labels(True)
        self.assertGreater(len(rows), 0)
        errors = [
            abs(
                row["difficulty"] + row["execution"]
                - row["penalty"] - row["total"] * 25.0
            )
            for _, row in rows
        ]
        self.assertLessEqual(max(errors), 0.01 + 1e-8)

    def test_train_subset_normalization_is_action_specific(self):
        ball_ids = [
            sample_id for sample_id, _ in read_rg_rubric_labels(True)
            if sample_id.startswith("Ball_")
        ][:20]
        stats = rubric_normalization_stats("Ball", ball_ids)
        self.assertEqual(tuple(stats), RG_RUBRIC_FACTORS)
        for value in stats.values():
            self.assertGreater(value["max"], value["min"])

    def test_factor_heads_are_linear_and_masked_loss_is_mean(self):
        module = RubricAuxiliary(2, RG_RUBRIC_FACTORS, STATS)
        self.assertTrue(all(
            isinstance(head, torch.nn.Linear)
            for head in module.heads.values()
        ))
        prediction = torch.zeros(2, 3)
        labels = {
            "difficulty": torch.tensor([1.0, 5.0]),
            "execution": torch.tensor([2.0, 10.0]),
            "penalty": torch.tensor([0.0, 2.0]),
            "factor_mask": torch.tensor([
                [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
            ]),
        }
        loss, per_factor = module.factor_loss(prediction, labels)
        self.assertEqual(set(per_factor), set(RG_RUBRIC_FACTORS))
        self.assertTrue(torch.allclose(loss, torch.tensor(0.0)))

    def test_verified_rule_uses_difficulty_execution_penalty(self):
        module = RubricAuxiliary(2, RG_RUBRIC_FACTORS, STATS)
        normalized = torch.tensor([[0.5, 0.5, 0.5]])
        reconstructed = module.rule_total_normalized(normalized, 25.0)
        expected = ((3.0 + 6.0 - 1.0) / 25.0)
        self.assertTrue(torch.allclose(
            reconstructed, torch.tensor([expected])
        ))

    def test_default_model_has_no_rubric_state_or_eval_compute(self):
        torch.manual_seed(11)
        base = small_pamfn()
        self.assertFalse(any(
            name.startswith("rubric_auxiliary.")
            for name in base.state_dict()
        ))
        base.eval()
        value = torch.randn(2, 8, 8)
        _, info = base({"V": value, "F": value, "A": value})
        self.assertNotIn("rubric_predictions", info)

    def test_rubric_preserves_common_pamfn_initialization(self):
        torch.manual_seed(17)
        base = small_pamfn()
        torch.manual_seed(17)
        rubric = small_pamfn(
            rubric_mode="factor_aux",
            rubric_factor_names=RG_RUBRIC_FACTORS,
            rubric_normalization_stats=STATS,
            rubric_rule_available=True,
            rubric_verified_rule="total=difficulty+execution-penalty",
        )
        self.assertEqual(
            state_dict_sha256(base.state_dict(), _pamfn_parameter),
            state_dict_sha256(rubric.state_dict(), _pamfn_parameter),
        )
        rubric.eval()
        value = torch.randn(2, 8, 8)
        _, info = rubric({"V": value, "F": value, "A": value})
        self.assertNotIn("rubric_predictions", info)
        rubric.rubric_diagnostics = True
        _, info = rubric({"V": value, "F": value, "A": value})
        self.assertEqual(tuple(info["rubric_predictions"].shape), (2, 3))

    def test_factor_rule_loss_and_checkpoint_metadata(self):
        model = small_pamfn(
            rubric_mode="factor_rule",
            rubric_factor_names=RG_RUBRIC_FACTORS,
            rubric_normalization_stats=STATS,
            rubric_rule_available=True,
            rubric_verified_rule="total=difficulty+execution-penalty",
            rubric_label_schema_hash="schema",
            rubric_dataset_label_file_hash={"rg_train": "hash"},
        )
        prediction = torch.tensor([0.3, 0.4], requires_grad=True)
        factors = torch.zeros(2, 3, requires_grad=True)
        labels = {
            "total": torch.tensor([0.32, 0.40]),
            "difficulty": torch.tensor([1.0, 1.0]),
            "execution": torch.tensor([2.0, 2.0]),
            "penalty": torch.tensor([0.0, 0.0]),
            "factor_mask": torch.ones(2, 3),
        }
        components = model.call_training_loss_components(
            prediction, torch.tensor([0.2, 0.5]),
            rubric_predictions=factors, rubric_labels=labels,
        )
        self.assertIn("rubric_factor_loss", components)
        self.assertIn("rubric_rule_loss", components)
        components["objective"].backward()
        self.assertIsNotNone(factors.grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        split = {
            "task": "Ball", "train_ids": ["a"],
            "validation_ids": ["b"], "test_ids": ["c"],
            "thresholds": [0.25, 0.5, 0.75],
        }
        payload = _phase_checkpoint_payload(
            model, optimizer, None, "Ball", 0, 0,
            "fulltrain", 1, 0, split, {},
        )
        self.assertEqual(payload["rubric_mode"], "factor_rule")
        self.assertEqual(payload["factor_names"], list(RG_RUBRIC_FACTORS))
        self.assertEqual(payload["lambda_factor"], 0.1)
        self.assertEqual(payload["lambda_rule"], 0.1)
        self.assertEqual(payload["label_schema_hash"], "schema")

    def test_factor_rule_rejects_unverified_rule(self):
        with self.assertRaisesRegex(ValueError, "verified rubric rule"):
            small_pamfn(
                rubric_mode="factor_rule",
                rubric_factor_names=RG_RUBRIC_FACTORS,
                rubric_normalization_stats=STATS,
            )


if __name__ == "__main__":
    unittest.main()
