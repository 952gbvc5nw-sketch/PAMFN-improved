import copy
import unittest

import torch

from models.temporal_cue import (
    TemporalCueModule,
    masked_softmax,
    masked_sparsemax,
)
from pipeline import train_epoch
from tests.test_oq_stcm_v2 import make_input, make_model


def metadata(batch=2, steps=16, valid=(16, 11)):
    return {
        "sample_id": [f"sample_{index}" for index in range(batch)],
        "valid_length": torch.tensor(valid[:batch]),
        "input_length": torch.full((batch,), steps),
    }


def load_common_state(target, source):
    target_state = target.state_dict()
    common = {
        name: value
        for name, value in source.state_dict().items()
        if name in target_state and target_state[name].shape == value.shape
    }
    target_state.update(common)
    target.load_state_dict(target_state, strict=True)


class MaskedWeightTest(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([
            [0.0, 0.0, 0.0, 8.0],
            [3.0, 1.0, -4.0, 9.0],
        ])
        self.mask = torch.tensor([
            [True, True, True, False],
            [True, True, False, False],
        ])

    def test_masked_softmax(self):
        weights = masked_softmax(self.logits, self.mask)
        self.assertTrue(torch.equal(
            weights.masked_select(~self.mask),
            torch.zeros(3),
        ))
        self.assertTrue(torch.allclose(
            weights.sum(dim=1), torch.ones(2)
        ))
        self.assertTrue(torch.allclose(
            weights[0, :3], torch.full((3,), 1 / 3)
        ))

    def test_masked_sparsemax(self):
        weights = masked_sparsemax(self.logits, self.mask)
        self.assertTrue(torch.equal(
            weights.masked_select(~self.mask),
            torch.zeros(3),
        ))
        self.assertTrue(torch.all(weights >= 0))
        self.assertTrue(torch.allclose(
            weights.sum(dim=1), torch.ones(2)
        ))
        self.assertTrue(torch.any(weights == 0))
        self.assertTrue(torch.allclose(
            weights[0, :3], torch.full((3,), 1 / 3)
        ))

    def test_all_invalid_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid position"):
            masked_sparsemax(
                torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool)
            )


class TemporalCueModuleTest(unittest.TestCase):
    def test_zero_initialization_and_shapes(self):
        for mode in (
                "dense", "sparse", "ordered_sparse_unguided",
                "ordered_quality_sparse"):
            module = TemporalCueModule(8, mode)
            temporal = torch.randn(2, 5, 8)
            global_source = temporal.mean(dim=1)
            mask = torch.tensor([
                [1, 1, 1, 1, 1],
                [1, 1, 1, 0, 0],
            ], dtype=torch.bool)
            quality = torch.linspace(-1, 1, 5).repeat(2, 1)
            result, info = module(
                temporal,
                global_source,
                mask,
                quality_coordinate=(
                    quality if mode == "ordered_quality_sparse" else None
                ),
            )
            self.assertTrue(torch.equal(result, global_source))
            self.assertTrue(torch.equal(
                module.residual[-1].weight,
                torch.zeros_like(module.residual[-1].weight),
            ))
            self.assertEqual(tuple(info["high_weights"].shape), (2, 5))
            self.assertTrue(torch.isfinite(result).all())

    def test_dense_sparse_parameter_counts_match(self):
        counts = []
        for mode in (
                "dense", "sparse", "ordered_sparse_unguided",
                "ordered_quality_sparse"):
            module = TemporalCueModule(8, mode)
            counts.append(sum(p.numel() for p in module.parameters()))
        self.assertEqual(len(set(counts)), 1)


class PAMFNCueIntegrationTest(unittest.TestCase):
    def test_pipeline_passes_metadata_and_epoch(self):
        model = make_model(
            temporal_cue_mode="ordered_quality_sparse"
        )
        inputs = make_input()
        batch = (
            inputs["V"],
            inputs["A"],
            inputs["F"],
            torch.tensor([0.2, 0.8]),
            metadata(),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        result = train_epoch(
            model,
            optimizer,
            None,
            [batch],
            current_epoch=5,
            total_epochs=100,
        )
        self.assertEqual(model.temporal_cue_guidance_scale, 0.5)
        self.assertIn(
            "cue_high_support_ratio", result["components"]
        )

    def test_default_model_has_no_cue_state(self):
        model = make_model()
        self.assertFalse(any(
            name.startswith("temporal_cue.")
            for name in model.state_dict()
        ))

    def test_initial_prediction_matches_corresponding_no_cue_model(self):
        cases = (
            ("dense", 0.0),
            ("sparse", 0.0),
            ("ordered_sparse_unguided", 1e-4),
            ("ordered_quality_sparse", 1e-4),
        )
        inputs = make_input()
        meta = metadata()
        for mode, weight in cases:
            base = make_model(
                ordinal_prototype_weight=weight,
                ordinal_quality_thresholds=(
                    (0.25, 0.5, 0.75) if weight else ()
                ),
            ).eval()
            cue = make_model(
                ordinal_prototype_weight=weight,
                ordinal_quality_thresholds=(
                    (0.25, 0.5, 0.75) if weight else ()
                ),
                temporal_cue_mode=mode,
            ).eval()
            load_common_state(cue, base)
            torch.manual_seed(31)
            expected = base(inputs)[0]
            torch.manual_seed(31)
            actual = cue(inputs, temporal_metadata=meta)[0]
            self.assertTrue(torch.equal(actual, expected), mode)

    def test_guidance_detach_and_ordered_loss_gradient(self):
        model = make_model(
            temporal_cue_mode="ordered_quality_sparse"
        ).train()
        with torch.no_grad():
            model.temporal_cue.residual[-1].weight.fill_(0.01)
        model.set_temporal_cue_epoch(1, 10)
        prediction, info = model(
            make_input(), temporal_metadata=metadata()
        )
        diagnostics = info["temporal_cue_diagnostics"]
        self.assertFalse(
            diagnostics["quality_coordinate_used"].requires_grad
        )
        self.assertLessEqual(
            float(diagnostics[
                "quality_coordinate"
            ].detach().max()), 1.0
        )
        self.assertGreaterEqual(
            float(diagnostics[
                "quality_coordinate"
            ].detach().min()), -1.0
        )
        prediction.sum().backward(retain_graph=True)
        self.assertIsNone(model.quality_axis.grad)
        self.assertIsNone(model.quality_prototypes.grad)
        model.zero_grad()
        components = model.call_training_loss_components(
            prediction,
            torch.tensor([0.2, 0.8]),
            **info,
        )
        components["objective"].backward()
        self.assertIsNotNone(model.quality_axis.grad)
        self.assertIsNotNone(model.quality_prototypes.grad)

    def test_guidance_warmup_and_unguided_coordinate(self):
        guided = make_model(
            temporal_cue_mode="ordered_quality_sparse"
        )
        guided.set_temporal_cue_epoch(0, 100)
        self.assertEqual(guided.temporal_cue_guidance_scale, 0.0)
        guided.set_temporal_cue_epoch(5, 100)
        self.assertEqual(guided.temporal_cue_guidance_scale, 0.5)
        guided.set_temporal_cue_epoch(10, 100)
        self.assertEqual(guided.temporal_cue_guidance_scale, 1.0)

        unguided = make_model(
            temporal_cue_mode="ordered_sparse_unguided"
        ).eval()
        _, info = unguided(
            make_input(), temporal_metadata=metadata()
        )
        self.assertTrue(torch.equal(
            info["temporal_cue_diagnostics"][
                "quality_coordinate_used"
            ],
            torch.zeros(2, 4),
        ))

    def test_checkpoint_reload_prediction(self):
        model = make_model(
            temporal_cue_mode="sparse",
            ordinal_prototype_weight=0.0,
            ordinal_quality_thresholds=(),
        ).eval()
        inputs = make_input()
        meta = metadata()
        torch.manual_seed(47)
        prediction = model(inputs, temporal_metadata=meta)[0]
        restored = make_model(
            temporal_cue_mode="sparse",
            ordinal_prototype_weight=0.0,
            ordinal_quality_thresholds=(),
        ).eval()
        restored.load_state_dict(
            copy.deepcopy(model.state_dict()), strict=True
        )
        torch.manual_seed(47)
        reproduced = restored(inputs, temporal_metadata=meta)[0]
        self.assertTrue(torch.equal(prediction, reproduced))

    def test_invalid_mode_combinations(self):
        with self.assertRaisesRegex(ValueError, "official MSE"):
            make_model(temporal_cue_mode="dense")
        with self.assertRaisesRegex(ValueError, "ordered prototypes"):
            make_model(
                temporal_cue_mode="ordered_quality_sparse",
                ordinal_prototype_weight=0.0,
                ordinal_quality_thresholds=(),
            )


if __name__ == "__main__":
    unittest.main()
