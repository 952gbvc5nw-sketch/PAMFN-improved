import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from models.pamfn import BaseModel, PAMFN
from models.reference_delta_scorer import (
    AntiSymmetricComparator,
    DELTA_MODES,
    ReferenceDeltaScorer,
    masked_mean_pool,
    pair_descriptor,
    pool_reference_features,
)
from pipeline_reference_delta import (
    _load_checkpoint_cpu,
    aggregate_reference_predictions,
    deterministic_derangement,
    pair_distribution,
    select_reference_bank,
    train_reference_epoch,
)
from pipeline import train_epoch
from utils.reproducibility import rng_state, restore_rng_state


def _small_pamfn():
    def branch(path):
        modality = "V" if "_rgb_" in path else (
            "F" if "_flow_" in path else "A"
        )
        return BaseModel(8, 4, 0.0, modality=modality)

    with mock.patch("models.pamfn._torch_load", side_effect=branch):
        return PAMFN(
            model_dim=4, fc_drop=0.0, fc_r=1, feat_drop=0.0,
            K=2, ms_heads=1, cm_heads=1, ckpt_dir="unused",
            rgb_ckpt_name="rgb", flow_ckpt_name="flow",
            audio_ckpt_name="audio", dataset_name="Ball",
        )


def _pooled(batch=3, dim=4, requires_grad=False):
    result = {}
    for stream in ("rgb", "flow", "audio", "mixed"):
        width = dim * 3 if stream == "mixed" else dim
        result[stream] = tuple(
            torch.randn(batch, width, requires_grad=requires_grad)
            for _ in range(3)
        )
    return result


class ReferenceDeltaTests(unittest.TestCase):
    def test_checkpoint_load_keeps_cpu_rng_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"query_rng_state": rng_state()}, path)
            checkpoint = _load_checkpoint_cpu(path)
            saved = checkpoint["query_rng_state"]
            self.assertEqual(saved["torch"].device.type, "cpu")
            self.assertEqual(saved["torch"].dtype, torch.uint8)
            restore_rng_state(saved)

    def test_frozen_modes_are_exact(self):
        self.assertEqual(DELTA_MODES, (
            "global_delta", "progressive_mixed_delta",
            "progressive_multimodal_delta",
        ))

    def test_derangement_is_reproducible_and_has_no_self_pair(self):
        first = deterministic_derangement(17, "Ball", 0, 3, 2)
        second = deterministic_derangement(17, "Ball", 0, 3, 2)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(first != np.arange(17)))

    def test_small_batch_raises_explicit_code(self):
        with self.assertRaisesRegex(ValueError, "REFERENCE_BATCH_TOO_SMALL"):
            deterministic_derangement(1, "Ball", 0)

    def test_pair_descriptor_contains_signed_absolute_and_product(self):
        query = torch.tensor([[2.0, -1.0]])
        reference = torch.tensor([[0.5, 3.0]])
        expected = torch.tensor([[1.5, -4.0, 1.5, 4.0, 1.0, -3.0]])
        torch.testing.assert_allclose(pair_descriptor(query, reference), expected)

    def test_antisymmetry_and_self_delta_hold_in_training(self):
        torch.manual_seed(7)
        model = AntiSymmetricComparator(5, dropout=0.3)
        model.train()
        query = torch.randn(6, 5)
        reference = torch.randn(6, 5)
        torch.manual_seed(9)
        forward = model(query, reference)
        torch.manual_seed(9)
        reverse = model(reference, query)
        torch.testing.assert_allclose(forward, -reverse, atol=1e-7, rtol=0)
        torch.manual_seed(11)
        self_delta = model(query, query)
        torch.testing.assert_allclose(
            self_delta, torch.zeros_like(self_delta), atol=0, rtol=0
        )

    def test_masked_pool_ignores_padding(self):
        feature = torch.tensor([[[2.0, 4.0, 100.0, 100.0]]])
        mask = torch.tensor([[True, True, False, False]])
        torch.testing.assert_allclose(
            masked_mean_pool(feature, mask), torch.tensor([[3.0]])
        )

    def test_masked_pool_rejects_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "empty valid sequence"):
            masked_mean_pool(
                torch.ones(1, 2, 3), torch.zeros(1, 3, dtype=torch.bool)
            )

    def test_pamfn_default_output_is_unchanged(self):
        torch.manual_seed(13)
        model = _small_pamfn().eval()
        inputs = {key: torch.randn(2, 8, 8) for key in ("V", "F", "A")}
        torch.manual_seed(17)
        before = model(inputs)
        model.reference_delta_diagnostics = False
        torch.manual_seed(17)
        after = model(inputs)
        torch.testing.assert_allclose(before[0], after[0], atol=0, rtol=0)
        self.assertEqual(before[1].keys(), after[1].keys())

    def test_absolute_one_step_matches_original_pipeline(self):
        class Dataset:
            def set_epoch(self, epoch):
                self.epoch = epoch

        class Loader:
            def __init__(self, batch):
                self.batch = batch
                self.dataset = Dataset()
                self.sampler = object()

            def __iter__(self):
                return iter((self.batch,))

        torch.manual_seed(31)
        original = _small_pamfn()
        reference = _small_pamfn()
        reference.load_state_dict(original.state_dict())
        inputs = [torch.randn(2, 8, 8) for _ in range(3)]
        label = torch.tensor([0.3, 0.7])
        metadata = {
            "sample_id": ["a", "b"],
            "crop_start": torch.tensor([0, 0]),
            "original_length": torch.tensor([8, 8]),
        }
        batch = (
            inputs[0], inputs[1], inputs[2], label, metadata,
            {"valid_mask": torch.ones(2, 8, dtype=torch.bool)},
        )
        first_optimizer = torch.optim.SGD(original.parameters(), lr=1e-3)
        second_optimizer = torch.optim.SGD(reference.parameters(), lr=1e-3)
        torch.manual_seed(37)
        train_epoch(original, first_optimizer, None, Loader(batch), 0)
        torch.manual_seed(37)
        train_reference_epoch(
            reference, second_optimizer, None, Loader(batch),
            "Ball", 0, 0, "absolute", batch,
        )
        for name, value in original.state_dict().items():
            torch.testing.assert_allclose(
                value, reference.state_dict()[name], atol=0, rtol=0
            )

    def test_three_stage_streams_and_masks_are_aligned(self):
        model = _small_pamfn().eval()
        model.reference_delta_diagnostics = True
        inputs = {key: torch.randn(2, 8, 8) for key in ("V", "F", "A")}
        inputs["valid_mask"] = torch.tensor([
            [True] * 6 + [False] * 2,
            [True] * 8,
        ])
        _, information = model(inputs)
        bundle = information["reference_delta_features"]
        for stream, stages in bundle["streams"].items():
            self.assertEqual(tuple(value.shape[2] for value in stages), (4, 2, 1))
            expected_channels = 12 if stream == "mixed" else 4
            self.assertTrue(all(value.shape[1] == expected_channels for value in stages))
        self.assertEqual(
            tuple(mask.shape for mask in bundle["valid_masks"]),
            ((2, 4), (2, 2), (2, 1)),
        )
        pooled = pool_reference_features(bundle)
        self.assertEqual(pooled["mixed"][2].shape, (2, 12))

    def test_export_requires_valid_mask(self):
        model = _small_pamfn().eval()
        model.reference_delta_diagnostics = True
        inputs = {key: torch.randn(2, 8, 8) for key in ("V", "F", "A")}
        with self.assertRaisesRegex(ValueError, "REQUIRES_VALID_MASK"):
            model(inputs)

    def test_global_delta_reads_only_stage3_mixed(self):
        query = _pooled(requires_grad=True)
        reference = _pooled(requires_grad=True)
        scorer = ReferenceDeltaScorer("global_delta", 4, 0.0)
        scorer(query, reference)["delta"].sum().backward()
        self.assertIsNotNone(query["mixed"][2].grad)
        self.assertIsNone(query["mixed"][0].grad)
        self.assertIsNone(query["rgb"][2].grad)

    def test_progressive_mixed_ignores_private_streams(self):
        query = _pooled()
        reference = _pooled()
        scorer = ReferenceDeltaScorer("progressive_mixed_delta", 4, 0.0).eval()
        first = scorer(query, reference)["delta"]
        changed = {
            key: tuple(value + 100 for value in stages)
            if key != "mixed" else stages
            for key, stages in query.items()
        }
        second = scorer(changed, reference)["delta"]
        torch.testing.assert_allclose(first, second, atol=0, rtol=0)

    def test_progressive_multimodal_reads_all_streams(self):
        query = _pooled(requires_grad=True)
        reference = _pooled(requires_grad=True)
        scorer = ReferenceDeltaScorer(
            "progressive_multimodal_delta", 4, 0.0
        )
        scorer(query, reference)["delta"].sum().backward()
        for stream in ("rgb", "flow", "audio", "mixed"):
            for value in query[stream]:
                self.assertIsNotNone(value.grad)
                self.assertGreater(float(value.grad.abs().sum()), 0.0)

    def test_deep_supervision_has_three_losses(self):
        scorer = ReferenceDeltaScorer(
            "progressive_mixed_delta", 4, 0.0
        )
        result = scorer(_pooled(), _pooled())
        losses = scorer.loss(result, torch.zeros(3))
        self.assertEqual(len(result["stage_deltas"]), 3)
        self.assertEqual(len(losses["stage_losses"]), 3)
        self.assertTrue(torch.isfinite(losses["objective"]))

    def test_target_delta_outside_normalized_range_is_rejected(self):
        scorer = ReferenceDeltaScorer("global_delta", 4, 0.0)
        result = scorer(_pooled(), _pooled())
        with self.assertRaisesRegex(ValueError, r"\[-1,1\]"):
            scorer.loss(result, torch.tensor([0.0, 1.1, -0.2]))

    def test_multi_reference_average_and_clipping(self):
        final, raw = aggregate_reference_predictions([0.2, 0.5, 0.8])
        self.assertAlmostEqual(final, 0.5)
        self.assertAlmostEqual(raw, 0.5)
        final, raw = aggregate_reference_predictions([1.1, 1.2, 1.3])
        self.assertEqual(final, 1.0)
        self.assertAlmostEqual(raw, 1.2)

    def test_reference_bank_is_unique_train_only_and_reproducible(self):
        rows = [("v{:02d}".format(index), index / 10.0) for index in range(10)]
        with mock.patch(
                "pipeline_reference_delta.read_labels", return_value=rows), mock.patch(
                "pipeline_reference_delta.file_sha256", return_value="hash"):
            first = select_reference_bank("Ball", 0)
            second = select_reference_bank("Ball", 0)
        identifiers = [row["video_id"] for row in first["references"]]
        self.assertEqual(first, second)
        self.assertEqual(len(set(identifiers)), 3)
        self.assertTrue(set(identifiers).issubset({row[0] for row in rows}))

    def test_pair_distribution_reports_requested_fields(self):
        result = pair_distribution([-0.5, -0.01, 0.0, 0.1, 0.4])
        required = {
            "mean", "std", "min", "max", "q10", "q25", "q50",
            "q75", "q90", "fraction_abs_lt_0p02",
            "fraction_abs_gt_0p2",
        }
        self.assertEqual(set(result), required)

    def test_scorer_checkpoint_reload_is_exact(self):
        query = _pooled()
        reference = _pooled()
        first = ReferenceDeltaScorer(
            "progressive_multimodal_delta", 4, 0.0
        ).eval()
        expected = first(query, reference)["delta"]
        second = ReferenceDeltaScorer(
            "progressive_multimodal_delta", 4, 0.0
        ).eval()
        second.load_state_dict(first.state_dict())
        actual = second(query, reference)["delta"]
        torch.testing.assert_allclose(expected, actual, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
