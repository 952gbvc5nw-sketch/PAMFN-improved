import os
import csv
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

from datasets import AQADataset
from models.pamfn import BaseModel, PAMFN
from models.temporal_scorer import (
    FSTES_EVAL_MODES,
    TemporalEvidenceScorer,
    fusion_state_bundle,
)
from pipeline_clean import load_checkpoint, save_checkpoint
from tools.summarize_scorer_stage_a import PAIRS, write_csv
from tools.evaluate_fstes_mechanism import (
    _cross_video_donors,
    _state_temporal_shuffle,
)


class FirstFeature(nn.Module):
    def forward(self, value):
        return value[:, :, 0]


class ZeroHead(nn.Module):
    def forward(self, value):
        return torch.zeros(
            value.shape[:2], device=value.device, dtype=value.dtype
        )


def small_pamfn(**overrides):
    def branch(path):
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
    with mock.patch("models.pamfn._torch_load", side_effect=branch):
        return PAMFN(**config)


class TemporalScorerTests(unittest.TestCase):
    def setUp(self):
        self.feature = torch.tensor([[[0.2], [0.4], [0.8], [1.0]]])
        self.mask = torch.tensor([[True, True, False, False]])

    def test_beta_initializes_to_point_one(self):
        model = TemporalEvidenceScorer(1, "segment_mean", 2)
        self.assertAlmostEqual(float(model.beta.detach()), 0.1, places=6)

    def test_stage_a_csv_accepts_mode_specific_diagnostic_columns(self):
        rows = [
            {"task": "Ball", "mode": "original"},
            {
                "task": "Ball", "mode": "fusion_state",
                "weight_vs_rgb_srcc": 0.25,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "diagnostics.csv")
            write_csv(path, rows)
            with open(path, "r", encoding="utf-8", newline="") as handle:
                loaded = list(csv.DictReader(handle))
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["weight_vs_rgb_srcc"], "")
        self.assertEqual(loaded[1]["weight_vs_rgb_srcc"], "0.25")

    def test_stage_a_registers_every_reported_pair(self):
        registered = {
            first + "_minus_" + second for first, second in PAIRS
        }
        required = {
            "segment_mean_minus_original",
            "weighted_segment_minus_segment_mean",
            "fusion_state_minus_original",
            "fusion_state_minus_weighted_segment",
        }
        self.assertTrue(required.issubset(registered))

    def _fusion_counterfactual_fixture(self):
        scorer = TemporalEvidenceScorer(3, "fusion_state", 2)
        scorer.eval()
        feature = torch.randn(2, 4, 3)
        mask = torch.tensor([
            [True, True, True, False],
            [True, True, True, True],
        ])
        policy = torch.softmax(torch.randn(2, 4, 2), dim=2)
        modal = torch.softmax(torch.randn(2, 4, 2, 3), dim=3)
        global_logit = torch.randn(2)
        final, info = scorer(
            feature, mask, global_logit, policy, modal,
            return_counterfactual_cache=True,
        )
        return scorer, feature, mask, global_logit, final, info

    def test_counterfactual_full_reproduces_scorer_forward(self):
        scorer, feature, mask, global_logit, expected, info = (
            self._fusion_counterfactual_fixture()
        )
        actual, diagnostics = scorer.counterfactual_from_cache(
            feature, mask, global_logit, info["local_evidence"],
            info["counterfactual_fusion_state"], "full",
        )
        torch.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        torch.testing.assert_allclose(
            diagnostics["weights"], info["weights"], rtol=0, atol=0
        )

    def test_counterfactual_branch_off_returns_trained_global_logit(self):
        scorer, feature, mask, global_logit, _, info = (
            self._fusion_counterfactual_fixture()
        )
        actual, diagnostics = scorer.counterfactual_from_cache(
            feature, mask, global_logit, info["local_evidence"],
            info["counterfactual_fusion_state"], "branch_off",
        )
        torch.testing.assert_allclose(actual, global_logit, rtol=0, atol=0)
        torch.testing.assert_allclose(
            diagnostics["temporal_residual"], torch.zeros(2),
            rtol=0, atol=0,
        )

    def test_uniform_counterfactual_uses_only_valid_segments(self):
        scorer, feature, mask, global_logit, _, info = (
            self._fusion_counterfactual_fixture()
        )
        _, diagnostics = scorer.counterfactual_from_cache(
            feature, mask, global_logit, info["local_evidence"],
            info["counterfactual_fusion_state"], "uniform_weight",
        )
        expected = mask.to(torch.float32) / mask.sum(
            dim=1, keepdim=True
        )
        torch.testing.assert_allclose(
            diagnostics["weights"], expected, rtol=0, atol=0
        )

    def test_zero_state_counterfactual_is_invariant_to_state_values(self):
        scorer, feature, mask, global_logit, _, info = (
            self._fusion_counterfactual_fixture()
        )
        first, first_info = scorer.counterfactual_from_cache(
            feature, mask, global_logit, info["local_evidence"],
            info["counterfactual_fusion_state"], "zero_fusion_state",
        )
        second, second_info = scorer.counterfactual_from_cache(
            feature, mask, global_logit, info["local_evidence"],
            torch.randn_like(info["counterfactual_fusion_state"]),
            "zero_fusion_state",
        )
        torch.testing.assert_allclose(first, second, rtol=0, atol=0)
        torch.testing.assert_allclose(
            first_info["weights"], second_info["weights"],
            rtol=0, atol=0,
        )

    def test_counterfactual_modes_raise_during_training(self):
        scorer, feature, mask, global_logit, _, info = (
            self._fusion_counterfactual_fixture()
        )
        scorer.train()
        with self.assertRaisesRegex(RuntimeError, "evaluation-only"):
            scorer.counterfactual_from_cache(
                feature, mask, global_logit, info["local_evidence"],
                info["counterfactual_fusion_state"], "uniform_weight",
            )

    def test_temporal_state_shuffle_is_deterministic_and_preserves_padding(self):
        state = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
        record = {
            "sample_id": "video", "fusion_state": state,
            "valid_mask": torch.tensor([[True, True, True, False]]),
        }
        first = _state_temporal_shuffle(record, 1000, "Ball")
        second = _state_temporal_shuffle(record, 1000, "Ball")
        torch.testing.assert_allclose(first, second, rtol=0, atol=0)
        torch.testing.assert_allclose(
            first[:, 3], state[:, 3], rtol=0, atol=0
        )

    def test_cross_video_shuffle_never_crosses_length_groups(self):
        records = [
            {
                "sample_id": str(index),
                "valid_mask": torch.tensor([[True] * length]),
            }
            for index, length in enumerate((2, 2, 3, 3, 4))
        ]
        donors, singleton_count, group_count = _cross_video_donors(
            records, 1000, "Ball"
        )
        self.assertEqual(singleton_count, 1)
        self.assertEqual(group_count, 3)
        for receiver, donor in donors.items():
            self.assertEqual(
                int(records[receiver]["valid_mask"].sum()),
                int(records[donor]["valid_mask"].sum()),
            )
            if int(records[receiver]["valid_mask"].sum()) != 4:
                self.assertNotEqual(receiver, donor)

    def test_fstes_eval_mode_list_is_frozen(self):
        self.assertEqual(FSTES_EVAL_MODES, (
            "full", "branch_off", "uniform_weight",
            "zero_fusion_state", "temporal_shuffle_state",
            "cross_video_shuffle_state",
        ))

    def test_default_and_explicit_original_pamfn_are_elementwise_identical(self):
        torch.manual_seed(17)
        default = small_pamfn()
        torch.manual_seed(17)
        explicit = small_pamfn(scorer_mode="original")
        explicit.load_state_dict(default.state_dict())
        default.eval()
        explicit.eval()
        value = {name: torch.randn(1, 8, 8) for name in ("V", "F", "A")}
        torch.manual_seed(29)
        expected = default(value)[0]
        torch.manual_seed(29)
        actual = explicit(value)[0]
        torch.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_segment_mean_uses_only_valid_segments(self):
        model = TemporalEvidenceScorer(1, "segment_mean", 2)
        model.evidence_head = FirstFeature()
        _, info = model(self.feature, self.mask, torch.zeros(1))
        expected = torch.tanh(torch.tensor([0.2, 0.4])).mean()
        torch.testing.assert_allclose(info["temporal_residual"], expected[None])
        self.assertEqual(info["weights"][0, 2:].sum().item(), 0.0)
        torch.testing.assert_allclose(
            info["weights"].sum(dim=1), torch.ones(1)
        )

    def test_zero_weight_logits_recover_segment_mean(self):
        mean = TemporalEvidenceScorer(1, "segment_mean", 2)
        weighted = TemporalEvidenceScorer(1, "weighted_segment", 2)
        mean.evidence_head = FirstFeature()
        weighted.evidence_head = FirstFeature()
        weighted.weight_head = ZeroHead()
        _, mean_info = mean(self.feature, self.mask, torch.zeros(1))
        _, weighted_info = weighted(self.feature, self.mask, torch.zeros(1))
        torch.testing.assert_allclose(
            mean_info["temporal_residual"],
            weighted_info["temporal_residual"],
        )

    def test_zero_evidence_recovers_original_prediction(self):
        model = TemporalEvidenceScorer(1, "segment_mean", 2)
        model.evidence_head = ZeroHead()
        global_logit = torch.tensor([0.7])
        final, _ = model(self.feature, self.mask, global_logit)
        torch.testing.assert_allclose(torch.sigmoid(final), torch.sigmoid(global_logit))

    def test_empty_mask_is_rejected(self):
        model = TemporalEvidenceScorer(1, "segment_mean", 2)
        with self.assertRaisesRegex(ValueError, "all-empty"):
            model(self.feature, torch.zeros_like(self.mask), torch.zeros(1))

    def test_ranked_enable_probability_definition(self):
        policy = torch.tensor([[[0.2, 0.3, 0.5]]])
        modal = torch.full((1, 1, 3, 3), 1.0 / 3.0)
        state, info = fusion_state_bundle(policy, modal)
        expected = torch.tensor([[[1.0, 0.8, 0.5]]])
        torch.testing.assert_allclose(
            info["fusion_enable_probabilities"], expected
        )
        self.assertEqual(state.shape[2], 9)

    def test_expected_modality_weights_sum_to_one(self):
        policy = torch.softmax(torch.randn(2, 5, 4), dim=2)
        modal = torch.softmax(torch.randn(2, 5, 4, 3), dim=3)
        _, info = fusion_state_bundle(policy, modal)
        torch.testing.assert_allclose(
            info["expected_modality_weights"].sum(dim=2),
            torch.ones(2, 5),
        )

    def test_policy_probabilities_must_sum_to_one(self):
        policy = torch.ones(1, 2, 3)
        modal = torch.full((1, 2, 3, 3), 1.0 / 3.0)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            fusion_state_bundle(policy, modal)

    def test_fusion_state_is_detached_but_feature_receives_gradient(self):
        model = TemporalEvidenceScorer(3, "fusion_state", 2)
        feature = torch.randn(2, 4, 3, requires_grad=True)
        policy_logits = torch.randn(2, 4, 2, requires_grad=True)
        modal_logits = torch.randn(2, 4, 2, 3, requires_grad=True)
        policy = torch.softmax(policy_logits, dim=2)
        modal = torch.softmax(modal_logits, dim=3)
        final, _ = model(
            feature, torch.ones(2, 4, dtype=torch.bool),
            torch.zeros(2), policy, modal,
        )
        final.sum().backward()
        self.assertIsNotNone(feature.grad)
        self.assertIsNone(policy_logits.grad)
        self.assertIsNone(modal_logits.grad)

    def test_zero_state_projection_ignores_fusion_state(self):
        model = TemporalEvidenceScorer(3, "fusion_state", 2)
        nn.init.zeros_(model.state_projection[1].weight)
        nn.init.zeros_(model.state_projection[1].bias)
        feature = torch.randn(1, 4, 3)
        mask = torch.ones(1, 4, dtype=torch.bool)
        modal = torch.full((1, 4, 2, 3), 1.0 / 3.0)
        first, _ = model(
            feature, mask, torch.zeros(1),
            torch.tensor([[[0.9, 0.1]]]).repeat(1, 4, 1), modal,
        )
        second, _ = model(
            feature, mask, torch.zeros(1),
            torch.tensor([[[0.1, 0.9]]]).repeat(1, 4, 1), modal,
        )
        torch.testing.assert_allclose(first, second)

    def test_no_nan_or_inf(self):
        model = TemporalEvidenceScorer(3, "fusion_state", 2)
        feature = torch.randn(2, 4, 3)
        policy = torch.softmax(torch.randn(2, 4, 2), dim=2)
        modal = torch.softmax(torch.randn(2, 4, 2, 3), dim=3)
        final, info = model(
            feature, torch.ones(2, 4, dtype=torch.bool),
            torch.randn(2), policy, modal,
        )
        self.assertTrue(torch.isfinite(final).all())
        self.assertTrue(torch.isfinite(info["weights"]).all())

    def test_checkpoint_reload_prediction_is_identical(self):
        model = TemporalEvidenceScorer(1, "weighted_segment", 2)
        expected = model(self.feature, self.mask, torch.zeros(1))[0]
        payload = {
            "state_dict": model.state_dict(), "task": "Ball", "seed": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "scorer.pt")
            save_checkpoint(path, payload)
            restored = TemporalEvidenceScorer(1, "weighted_segment", 2)
            load_checkpoint(path, restored, expected_task="Ball", expected_seed=0)
        actual = restored(self.feature, self.mask, torch.zeros(1))[0]
        torch.testing.assert_allclose(actual, expected)

    def test_full_pamfn_scorer_state_is_aligned(self):
        model = small_pamfn(scorer_mode="fusion_state")
        model.eval()
        value = {name: torch.randn(2, 8, 8) for name in ("V", "F", "A")}
        value["valid_mask"] = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0, 0, 0],
        ], dtype=torch.bool)
        torch.manual_seed(13)
        prediction, info = model(value)
        self.assertEqual(tuple(prediction.shape), (2, 1))
        scorer = info["scorer_diagnostics"]
        self.assertEqual(tuple(scorer["weights"].shape), (2, 2))
        self.assertEqual(scorer["weights"][1, 1].item(), 0.0)
        torch.testing.assert_allclose(
            scorer["weights"].sum(dim=1), torch.ones(2)
        )

    def test_full_pamfn_policy_and_modal_probabilities_are_normalized(self):
        model = small_pamfn(scorer_mode="fusion_state")
        model.eval()
        value = {name: torch.randn(1, 8, 8) for name in ("V", "F", "A")}
        value["valid_mask"] = torch.ones(1, 8, dtype=torch.bool)
        torch.manual_seed(5)
        _, info = model(value)
        diagnostics = info["scorer_diagnostics"]
        torch.testing.assert_allclose(
            diagnostics["expected_modality_weights"].sum(dim=2),
            torch.ones(1, 2),
        )

    def test_different_k_produces_k_plus_six_state_dimensions(self):
        for k in (2, 6, 8):
            policy = torch.full((1, 3, k), 1.0 / k)
            modal = torch.full((1, 3, k, 3), 1.0 / 3.0)
            state, _ = fusion_state_bundle(policy, modal)
            self.assertEqual(state.shape[2], k + 6)

    def test_beta_receives_nonzero_gradient(self):
        model = TemporalEvidenceScorer(1, "segment_mean", 2)
        model.evidence_head = FirstFeature()
        final, _ = model(self.feature, self.mask, torch.zeros(1))
        final.sum().backward()
        self.assertIsNotNone(model.raw_beta.grad)
        self.assertGreater(abs(float(model.raw_beta.grad)), 0)

    def test_repeated_evaluation_with_same_seed_is_identical(self):
        model = small_pamfn(scorer_mode="weighted_segment")
        model.eval()
        value = {name: torch.randn(1, 8, 8) for name in ("V", "F", "A")}
        value["valid_mask"] = torch.ones(1, 8, dtype=torch.bool)
        torch.manual_seed(101)
        first = model(value)[0]
        torch.manual_seed(101)
        second = model(value)[0]
        torch.testing.assert_allclose(first, second, rtol=0, atol=0)

    def test_dataset_opt_in_mask_preserves_true_length(self):
        values = {
            "sample": torch.randn(5, 8).numpy(),
        }
        data = {"rgb": values, "flow": values, "audio": values}
        with mock.patch(
                "datasets.read_labels", return_value=[("sample", 0.5)]), \
                mock.patch.object(AQADataset, "read_data", return_value=data):
            dataset = AQADataset(
                "Ball", "unused", "rgb", "flow", "audio",
                is_train=True, segments=8, return_valid_mask=True,
            )
            sample = dataset[0]
        self.assertEqual(len(sample), 6)
        self.assertEqual(sample[5]["valid_mask"].tolist(), [
            True, True, True, True, True, False, False, False,
        ])

    def test_original_dataset_tuple_is_unchanged(self):
        values = {"sample": torch.randn(8, 8).numpy()}
        data = {"rgb": values, "flow": values, "audio": values}
        with mock.patch(
                "datasets.read_labels", return_value=[("sample", 0.5)]), \
                mock.patch.object(AQADataset, "read_data", return_value=data):
            dataset = AQADataset(
                "Ball", "unused", "rgb", "flow", "audio",
                is_train=True, segments=8,
            )
            sample = dataset[0]
        self.assertEqual(len(sample), 5)

    def test_original_checkpoint_loads_without_scorer_keys(self):
        original = small_pamfn()
        restored = small_pamfn()
        restored.load_state_dict(original.state_dict())
        self.assertFalse(any(
            name.startswith("temporal_scorer.")
            for name in original.state_dict()
        ))


if __name__ == "__main__":
    unittest.main()
