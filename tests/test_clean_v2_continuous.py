import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from datasets import quality_grade_centers_from_rows
from models.pamfn import BaseModel, PAMFN
from pipeline_clean import (
    _pamfn_parameter,
    clean_selection_key,
    load_checkpoint,
    save_checkpoint,
    score_collapsed,
    select_best_history_record,
)


def _model(order_scale=0.1):
    def load_branch(path):
        modality = "V" if "_rgb_" in path else (
            "F" if "_flow_" in path else "A"
        )
        return BaseModel(8, 4, 0.0, modality=modality)

    with mock.patch("models.pamfn._torch_load", side_effect=load_branch):
        return PAMFN(
            model_dim=4, fc_drop=0.0, fc_r=1, feat_drop=0.0,
            K=2, ms_heads=1, cm_heads=1, ckpt_dir="unused",
            rgb_ckpt_name="rgb", flow_ckpt_name="flow",
            audio_ckpt_name="audio", dataset_name="Ball",
            ordinal_prototype_weight=1e-4,
            ordinal_quality_thresholds=(0.2, 0.45, 0.75),
            ordinal_num_grades=4, ordinal_prototype_dim=8,
            ordinal_prototype_order_scale=order_scale,
            ordinal_prototype_target_mode="continuous",
            ordinal_grade_centers=(0.1, 0.3, 0.6, 0.9),
        )


class CleanV2ContinuousTests(unittest.TestCase):
    def assertTensorClose(self, actual, expected, atol=1e-7):
        self.assertTrue(
            torch.allclose(actual, expected, rtol=1e-5, atol=atol),
            msg=f"max difference={(actual - expected).abs().max().item()}",
        )

    def test_frozen_score_collapse_rule(self):
        self.assertTrue(score_collapsed(0.0199, 0.0, 1.0))
        self.assertTrue(score_collapsed(0.5, 0.1, 0.1499))
        self.assertFalse(score_collapsed(0.02, 0.1, 0.151))

    def test_guarded_selection_excludes_collapse(self):
        records = [
            {"epoch": 0, "validation": {
                "srcc": 0.99, "mse": 0.3, "score_collapse": True,
            }},
            {"epoch": 1, "validation": {
                "srcc": 0.98, "mse": 0.01, "score_collapse": False,
            }},
        ]
        selected, _ = select_best_history_record(
            records, "collapse_guarded_srcc"
        )
        self.assertEqual(selected["epoch"], 1)
        selected, _ = select_best_history_record(records, "srcc_only")
        self.assertEqual(selected["epoch"], 0)

    def test_guarded_selection_uses_logged_srcc_tie_break(self):
        first = {"srcc": 0.98121, "mse": 0.02, "score_collapse": False}
        second = {"srcc": 0.98119, "mse": 0.01, "score_collapse": False}
        self.assertEqual(
            clean_selection_key(first, "collapse_guarded_srcc")[0],
            clean_selection_key(second, "collapse_guarded_srcc")[0],
        )
        selected, _ = select_best_history_record([
            {"epoch": 0, "validation": first},
            {"epoch": 1, "validation": second},
        ], "collapse_guarded_srcc")
        self.assertEqual(selected["epoch"], 1)

    def test_grade_centers_are_per_grade_medians(self):
        rows = [
            ("a", 0.1), ("b", 0.2),
            ("c", 0.3), ("d", 0.4),
            ("e", 0.6), ("f", 0.7),
            ("g", 0.8), ("h", 0.9),
        ]
        centers = quality_grade_centers_from_rows(
            rows, (0.25, 0.5, 0.75)
        )
        np.testing.assert_allclose(centers, (0.15, 0.35, 0.65, 0.85))

    def test_continuous_targets_interpolate_adjacent_centers(self):
        model = _model()
        target = torch.tensor([0.0, 0.1, 0.2, 0.45, 0.9, 1.0])
        actual = model._continuous_prototype_targets(target, torch.float32)
        expected = torch.tensor([
            [1., 0., 0., 0.],
            [1., 0., 0., 0.],
            [.5, .5, 0., 0.],
            [0., .5, .5, 0.],
            [0., 0., 0., 1.],
            [0., 0., 0., 1.],
        ])
        self.assertTensorClose(actual, expected)
        self.assertTensorClose(actual.sum(1), torch.ones(6))
        self.assertTrue(torch.all(actual >= 0))

    def test_continuous_loss_adds_no_score_consistency_term(self):
        model = _model(order_scale=0.1)
        prediction = torch.tensor([0.2, 0.8], requires_grad=True)
        label = torch.tensor([0.2, 0.8])
        embedding = torch.nn.functional.normalize(
            torch.randn(2, 8), dim=1
        )
        components = model.call_training_loss_components(
            prediction, label, quality_embedding=embedding
        )
        self.assertEqual(set(components), {
            "score_mse", "prototype_classification", "prototype_order",
            "weighted_auxiliary", "objective",
        })
        components["objective"].backward()
        self.assertIsNotNone(model.quality_prototypes.grad)
        self.assertIsNotNone(model.quality_axis.grad)

    def test_unordered_and_ordered_continuous_differ_only_by_order_scale(self):
        torch.manual_seed(17)
        unordered = _model(order_scale=0.0)
        torch.manual_seed(17)
        ordered = _model(order_scale=0.1)
        self.assertEqual(
            unordered.state_dict().keys(), ordered.state_dict().keys()
        )
        for name in unordered.state_dict():
            self.assertTensorClose(
                unordered.state_dict()[name], ordered.state_dict()[name]
            )
        self.assertEqual(unordered.ordinal_prototype_order_scale, 0.0)
        self.assertEqual(ordered.ordinal_prototype_order_scale, 0.1)

    def test_grade_centers_round_trip_in_checkpoint(self):
        model = _model()
        payload = {"state_dict": model.state_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = directory + "/model.pt"
            save_checkpoint(path, payload)
            restored = _model()
            load_checkpoint(path, restored)
        self.assertTensorClose(
            restored.ordinal_grade_centers,
            torch.tensor([0.1, 0.3, 0.6, 0.9]),
        )
        self.assertFalse(_pamfn_parameter("ordinal_grade_centers"))


if __name__ == "__main__":
    unittest.main()
