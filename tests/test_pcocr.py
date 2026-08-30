import inspect
import unittest
from types import MethodType, SimpleNamespace

import torch
import torch.nn as nn

from datasets import AQADataset

from models.ordinal_contrastive import (
    ORDINAL_CONTRASTIVE_MODES,
    contrastive_warmup_scale,
    fixed_ordinal_margin_matrix,
    ordinal_contrastive_loss,
    prototype_calibrated_margin_matrix,
)
from models.pamfn import PAMFN


def _ordered_geometry():
    prototypes = torch.tensor([
        [-1.0, 0.0],
        [-0.3, 1.0],
        [0.4, 1.0],
        [1.0, 0.0],
    ])
    axis = torch.tensor([1.0, 0.0])
    return prototypes, axis


def _stub(mode="none"):
    prototypes, axis = _ordered_geometry()
    stub = SimpleNamespace(
        shared_rank_weight=0.0,
        shared_list_weight=0.0,
        ordinal_grade_weight=0.0,
        ordinal_prototype_weight=0.0001,
        ordinal_prototype_temperature=0.1,
        ordinal_prototype_order_margin=0.1,
        ordinal_prototype_order_scale=0.1,
        ordinal_contrastive_mode=mode,
        ordinal_num_grades=4,
        ordinal_thresholds=torch.tensor([0.25, 0.50, 0.75]),
        quality_prototypes=nn.Parameter(prototypes.clone()),
        quality_axis=nn.Parameter(axis.clone()),
        mse=nn.MSELoss(),
        _ordinal_contrastive_margin=None,
        _ordinal_contrastive_margin_diagnostics=None,
        _ordinal_contrastive_warmup=1.0,
    )
    for name in (
            "set_ordinal_contrastive_epoch",
            "_ordinal_soft_targets",
            "_ordinal_prototype_loss_components",
            "_ordinal_contrastive_loss_components"):
        setattr(stub, name, MethodType(getattr(PAMFN, name), stub))
    return stub


class MarginTest(unittest.TestCase):
    def test_modes_are_frozen(self):
        self.assertEqual(ORDINAL_CONTRASTIVE_MODES, (
            "none", "npair", "fixed_ordinal_margin",
            "prototype_calibrated",
        ))

    def test_fixed_shape(self):
        self.assertEqual(
            tuple(fixed_ordinal_margin_matrix(4).shape), (4, 4)
        )

    def test_fixed_diagonal_is_zero(self):
        margin = fixed_ordinal_margin_matrix(4)
        self.assertTrue(torch.equal(torch.diag(margin), torch.zeros(4)))

    def test_fixed_gap_values(self):
        margin = fixed_ordinal_margin_matrix(4)
        self.assertAlmostEqual(float(margin[0, 1]), 0.1, places=6)
        self.assertAlmostEqual(float(margin[0, 3]), 0.3, places=6)

    def test_fixed_is_symmetric(self):
        margin = fixed_ordinal_margin_matrix(4)
        self.assertTrue(torch.equal(margin, margin.t()))

    def test_calibrated_is_symmetric(self):
        prototypes, axis = _ordered_geometry()
        margin, diagnostics = prototype_calibrated_margin_matrix(
            prototypes, axis
        )
        self.assertFalse(diagnostics["fallback"])
        self.assertTrue(torch.allclose(margin, margin.t()))

    def test_calibrated_max_margin(self):
        prototypes, axis = _ordered_geometry()
        margin, _ = prototype_calibrated_margin_matrix(prototypes, axis)
        self.assertAlmostEqual(float(margin.max()), 0.3, places=6)

    def test_calibrated_uses_prototype_spacing(self):
        prototypes, axis = _ordered_geometry()
        margin, _ = prototype_calibrated_margin_matrix(prototypes, axis)
        self.assertNotAlmostEqual(
            float(margin[0, 1]), float(margin[1, 2]), places=4
        )

    def test_nonordered_geometry_falls_back(self):
        prototypes, axis = _ordered_geometry()
        prototypes = prototypes.flip(0)
        margin, diagnostics = prototype_calibrated_margin_matrix(
            prototypes, axis
        )
        self.assertTrue(diagnostics["fallback"])
        self.assertTrue(torch.allclose(
            margin, fixed_ordinal_margin_matrix(4)
        ))

    def test_degenerate_geometry_falls_back(self):
        prototypes = torch.ones(4, 2)
        margin, diagnostics = prototype_calibrated_margin_matrix(
            prototypes, torch.tensor([1.0, 0.0])
        )
        self.assertTrue(diagnostics["fallback"])
        self.assertTrue(torch.isfinite(margin).all())

    def test_calibrated_margin_is_detached(self):
        prototypes, axis = _ordered_geometry()
        prototypes.requires_grad_()
        axis.requires_grad_()
        margin, _ = prototype_calibrated_margin_matrix(prototypes, axis)
        self.assertFalse(margin.requires_grad)

    def test_tiny_positive_gap_is_legal_when_span_is_large(self):
        prototypes = torch.tensor([
            [-1.0, 0.0], [-0.9999995, 0.001],
            [0.0, 1.0], [1.0, 0.0],
        ])
        margin, diagnostics = prototype_calibrated_margin_matrix(
            prototypes, torch.tensor([1.0, 0.0])
        )
        self.assertFalse(diagnostics["fallback"])
        self.assertTrue(torch.isfinite(margin).all())


class WarmupTest(unittest.TestCase):
    def test_first_epoch_scale_for_100_epochs(self):
        self.assertAlmostEqual(contrastive_warmup_scale(0, 100), 0.1)

    def test_tenth_epoch_reaches_one(self):
        self.assertAlmostEqual(contrastive_warmup_scale(9, 100), 1.0)

    def test_late_epoch_stays_one(self):
        self.assertAlmostEqual(contrastive_warmup_scale(99, 100), 1.0)

    def test_short_run_has_valid_warmup(self):
        self.assertAlmostEqual(contrastive_warmup_scale(0, 2), 1.0)

    def test_invalid_total_epochs_rejected(self):
        with self.assertRaises(ValueError):
            contrastive_warmup_scale(0, 0)


class LossTest(unittest.TestCase):
    def setUp(self):
        self.grades = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        self.embedding = torch.tensor([
            [1.0, 0.0], [0.9, 0.1],
            [0.7, 0.7], [0.6, 0.8],
            [0.0, 1.0], [-0.1, 0.9],
            [-1.0, 0.0], [-0.9, -0.1],
        ])

    def test_invalid_embedding_rank(self):
        with self.assertRaises(ValueError):
            ordinal_contrastive_loss(
                self.embedding.unsqueeze(0), self.grades,
                fixed_ordinal_margin_matrix(4),
            )

    def test_batch_size_mismatch(self):
        with self.assertRaises(ValueError):
            ordinal_contrastive_loss(
                self.embedding, self.grades[:-1],
                fixed_ordinal_margin_matrix(4),
            )

    def test_nonsquare_margin_rejected(self):
        with self.assertRaises(ValueError):
            ordinal_contrastive_loss(
                self.embedding, self.grades, torch.zeros(4, 3)
            )

    def test_out_of_range_grade_rejected(self):
        grades = self.grades.clone()
        grades[-1] = 4
        with self.assertRaises(ValueError):
            ordinal_contrastive_loss(
                self.embedding, grades,
                fixed_ordinal_margin_matrix(4),
            )

    def test_all_unique_grades_return_zero(self):
        embedding = torch.eye(4, requires_grad=True)
        loss, diagnostics = ordinal_contrastive_loss(
            embedding, torch.arange(4),
            fixed_ordinal_margin_matrix(4),
        )
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(float(diagnostics["valid_anchor_count"]), 0.0)
        loss.backward()
        self.assertIsNotNone(embedding.grad)

    def test_single_grade_batch_returns_zero(self):
        loss, diagnostics = ordinal_contrastive_loss(
            self.embedding[:4], torch.zeros(4, dtype=torch.long),
            fixed_ordinal_margin_matrix(4),
        )
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(float(diagnostics["triplet_count"]), 0.0)

    def test_valid_anchor_count(self):
        _, diagnostics = ordinal_contrastive_loss(
            self.embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        self.assertEqual(float(diagnostics["valid_anchor_count"]), 8.0)

    def test_all_grade_gaps_are_counted(self):
        _, diagnostics = ordinal_contrastive_loss(
            self.embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        for gap in (1, 2, 3):
            self.assertGreater(
                float(diagnostics[f"gap{gap}_triplet_count"]), 0.0
            )

    def test_loss_is_finite(self):
        loss, _ = ordinal_contrastive_loss(
            self.embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        self.assertTrue(torch.isfinite(loss))

    def test_embedding_receives_gradient(self):
        generator = torch.Generator().manual_seed(7)
        embedding = torch.randn(
            self.embedding.shape, generator=generator
        ).requires_grad_()
        loss, _ = ordinal_contrastive_loss(
            embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        loss.backward()
        self.assertIsNotNone(embedding.grad)
        self.assertGreater(float(embedding.grad.abs().sum()), 0.0)

    def test_positive_similarity_diagnostic(self):
        _, diagnostics = ordinal_contrastive_loss(
            self.embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        self.assertGreater(
            float(diagnostics["positive_similarity"]),
            float(diagnostics["negative_similarity"]),
        )

    def test_fixed_margin_not_weaker_than_npair(self):
        fixed_loss, _ = ordinal_contrastive_loss(
            self.embedding, self.grades,
            fixed_ordinal_margin_matrix(4),
        )
        npair_loss, _ = ordinal_contrastive_loss(
            self.embedding, self.grades, torch.zeros(4, 4)
        )
        self.assertGreaterEqual(float(fixed_loss), float(npair_loss))

    def test_similarity_matrix_is_cosine_symmetric(self):
        normalized = torch.nn.functional.normalize(self.embedding, dim=1)
        similarity = normalized @ normalized.t()
        self.assertTrue(torch.allclose(similarity, similarity.t()))
        self.assertTrue(torch.allclose(
            torch.diag(similarity), torch.ones(len(self.embedding)),
            atol=1e-6,
        ))

    def test_positive_negative_and_self_masks(self):
        same = self.grades[:, None] == self.grades[None, :]
        same.fill_diagonal_(False)
        different = self.grades[:, None] != self.grades[None, :]
        self.assertFalse(bool(torch.diag(same).any()))
        self.assertTrue(bool((same & different).sum() == 0))
        self.assertEqual(int(same[0].sum()), 1)
        self.assertEqual(int(different[0].sum()), 6)

    def test_anchor_balanced_reduction_matches_manual(self):
        embedding = torch.tensor([
            [1.0, 0.0], [0.8, 0.2], [0.0, 1.0],
            [0.2, 0.8], [-1.0, 0.0], [-0.8, 0.2],
        ])
        grades = torch.tensor([0, 0, 1, 1, 2, 2])
        margins = fixed_ordinal_margin_matrix(3)
        loss, _ = ordinal_contrastive_loss(embedding, grades, margins)
        z = torch.nn.functional.normalize(embedding, dim=1)
        similarity = z @ z.t()
        manual = []
        for anchor in range(len(grades)):
            positive = torch.nonzero(
                (grades == grades[anchor])
                & (torch.arange(len(grades)) != anchor)
            ).reshape(-1)
            negative = torch.nonzero(grades != grades[anchor]).reshape(-1)
            hinge = torch.relu(
                similarity[anchor, negative, None]
                - similarity[anchor, positive][None, :]
                + margins[grades[anchor], grades[negative], None]
            )
            manual.append(hinge.mean())
        self.assertTrue(torch.allclose(loss, torch.stack(manual).mean()))

    def test_batch_size_one_returns_safe_differentiable_zero(self):
        embedding = torch.randn(1, 5, requires_grad=True)
        loss, diagnostics = ordinal_contrastive_loss(
            embedding, torch.tensor([0]), fixed_ordinal_margin_matrix(4)
        )
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(float(diagnostics["empty_contrastive_batch"]), 1.0)
        loss.backward()
        self.assertIsNotNone(embedding.grad)


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.prediction = torch.tensor([0.2, 0.4, 0.6, 0.8])
        self.target = torch.tensor([0.1, 0.4, 0.6, 0.9])
        self.embedding = torch.tensor([
            [1.0, 0.0], [0.9, 0.1],
            [-0.9, 0.1], [-1.0, 0.0],
        ], requires_grad=True)

    def test_none_keeps_legacy_component_keys(self):
        stub = _stub("none")
        components = PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        self.assertEqual(set(components), {
            "score_mse", "prototype_classification",
            "prototype_order", "weighted_auxiliary", "objective",
        })

    def test_none_objective_matches_old_formula(self):
        stub = _stub("none")
        components = PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        expected = components["score_mse"] + 0.0001 * (
            components["prototype_classification"]
            + 0.1 * components["prototype_order"]
        )
        self.assertTrue(torch.equal(components["objective"], expected))

    def test_contrastive_mode_adds_diagnostics(self):
        stub = _stub("prototype_calibrated")
        stub.set_ordinal_contrastive_epoch(0, 100)
        components = PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        self.assertIn("ordinal_contrastive", components)
        self.assertIn("contrastive_margin_fallback", components)

    def test_total_loss_uses_single_prototype_weight(self):
        stub = _stub("fixed_ordinal_margin")
        stub.set_ordinal_contrastive_epoch(9, 100)
        components = PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        expected_aux = (
            components["prototype_classification"]
            + 0.1 * components["prototype_order"]
            + components["ordinal_contrastive"]
        )
        self.assertTrue(torch.allclose(
            components["weighted_auxiliary"], 0.0001 * expected_aux
        ))

    def test_warmup_scales_contrastive_term(self):
        stub = _stub("fixed_ordinal_margin")
        stub.set_ordinal_contrastive_epoch(0, 100)
        components = PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        base_aux = (
            components["prototype_classification"]
            + 0.1 * components["prototype_order"]
        )
        delta = components["weighted_auxiliary"] / 0.0001 - base_aux
        self.assertTrue(torch.allclose(
            delta, 0.1 * components["ordinal_contrastive"], atol=1e-6
        ))

    def test_epoch_margin_is_cached(self):
        stub = _stub("prototype_calibrated")
        stub.set_ordinal_contrastive_epoch(0, 100)
        pointer = stub._ordinal_contrastive_margin.data_ptr()
        PAMFN.call_training_loss_components(
            stub, self.prediction, self.target,
            quality_embedding=self.embedding,
        )
        self.assertEqual(
            pointer, stub._ordinal_contrastive_margin.data_ptr()
        )

    def test_npair_epoch_margin_is_zero(self):
        stub = _stub("npair")
        stub.set_ordinal_contrastive_epoch(0, 100)
        self.assertEqual(float(stub._ordinal_contrastive_margin.sum()), 0.0)

    def test_margin_path_does_not_update_prototypes_or_axis(self):
        stub = _stub("prototype_calibrated")
        stub.set_ordinal_contrastive_epoch(0, 100)
        loss, _ = stub._ordinal_contrastive_loss_components(
            self.embedding, self.target
        )
        loss.backward()
        self.assertIsNone(stub.quality_prototypes.grad)
        self.assertIsNone(stub.quality_axis.grad)

    def test_no_new_inference_branch(self):
        source = inspect.getsource(PAMFN.forward)
        self.assertNotIn("ordinal_contrastive_loss", source)
        self.assertNotIn("ordinal_contrastive_mode", source)

    def test_pcocr_module_has_no_trainable_module(self):
        import models.ordinal_contrastive as module
        module_classes = [
            value for value in vars(module).values()
            if inspect.isclass(value) and issubclass(value, nn.Module)
        ]
        self.assertEqual(module_classes, [])

    def test_contrastive_gradient_reaches_real_projector(self):
        projector = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            projector.weight.copy_(torch.tensor([
                [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
            ]))
        source = torch.tensor([
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [1.0, 0.1, 0.0], [0.9, 0.1, 0.0],
        ])
        embedding = torch.nn.functional.normalize(projector(source), dim=1)
        loss, _ = ordinal_contrastive_loss(
            embedding, torch.tensor([0, 0, 1, 1]),
            fixed_ordinal_margin_matrix(4),
        )
        loss.backward()
        self.assertIsNotNone(projector.weight.grad)
        self.assertGreater(float(projector.weight.grad.abs().sum()), 0.0)

    def test_prototype_ce_updates_prototypes(self):
        stub = _stub("none")
        prototype_loss, _ = stub._ordinal_prototype_loss_components(
            self.embedding, self.target
        )
        prototype_loss.backward(retain_graph=True)
        self.assertIsNotNone(stub.quality_prototypes.grad)
        self.assertGreater(
            float(stub.quality_prototypes.grad.abs().sum()), 0.0
        )

    def test_order_loss_updates_axis(self):
        stub = _stub("none")
        # Use a non-collinear axis with at least one violated adjacent gap.
        stub.quality_axis = nn.Parameter(torch.tensor([0.3, -0.7]))
        _, order_loss = stub._ordinal_prototype_loss_components(
            self.embedding, self.target
        )
        order_loss.backward()
        self.assertIsNotNone(stub.quality_axis.grad)
        self.assertGreater(float(stub.quality_axis.grad.abs().sum()), 0.0)


class DatasetCompatibilityTest(unittest.TestCase):
    @staticmethod
    def _dataset(return_sample_id=False, return_audit_metadata=False):
        dataset = AQADataset.__new__(AQADataset)
        dataset.labels = [("sample", 0.5)]
        feature = torch.zeros(4, 2).numpy()
        dataset.datas = {
            "rgb": {"sample": feature},
            "flow": {"sample": feature},
            "audio": {"sample": feature},
        }
        dataset.squeeze_rgb_feat = None
        dataset.squeeze_flow_feat = None
        dataset.is_train = False
        dataset.segments = 4
        dataset.return_sample_id = return_sample_id
        dataset.return_audit_metadata = return_audit_metadata
        dataset.audit_crop = False
        return dataset

    def test_default_metadata_remains_zero(self):
        self.assertEqual(self._dataset()[0][4], 0)

    def test_legacy_return_sample_id_remains_string(self):
        self.assertEqual(
            self._dataset(return_sample_id=True)[0][4], "sample"
        )

    def test_audit_metadata_is_explicit(self):
        metadata = self._dataset(return_audit_metadata=True)[0][4]
        self.assertEqual(metadata["sample_id"], "sample")
        self.assertEqual(metadata["crop_start"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
