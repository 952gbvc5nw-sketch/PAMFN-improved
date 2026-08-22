import os
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.shared_quality import SharedQualityObjective
from pipeline_joint_quality import (
    JointQualitySystem,
    load_joint_checkpoint,
    save_joint_checkpoint,
    train_joint_epoch,
)


def _assert_close(actual, expected, rtol=1e-5, atol=1e-8):
    if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
        difference = (actual - expected).abs().max().item()
        raise AssertionError(
            f"tensors are not close; max difference={difference}"
        )


def _thresholds(actions, num_grades=4):
    values = tuple(
        index / num_grades for index in range(1, num_grades)
    )
    return {action: values for action in actions}


def _objective(mode, actions=("A", "B", "C", "D"), dim=8):
    return SharedQualityObjective(
        actions=actions,
        thresholds=_thresholds(actions),
        quality_mode=mode,
        num_grades=4,
        prototype_dim=dim,
        temperature=0.1,
        order_margin=0.1,
        residual_rho=0.2,
    )


class ToyQualityModel(nn.Module):
    def __init__(self, input_dim=3, quality_dim=8):
        super().__init__()
        self.score = nn.Linear(input_dim, 1)
        self.quality_projector = nn.Linear(input_dim, quality_dim)

    def forward(self, model_input):
        value = model_input["V"]
        return torch.sigmoid(self.score(value)), {
            "quality_embedding": F.normalize(
                self.quality_projector(value), dim=1
            )
        }


class ToyAQADataset(TensorDataset):
    def __init__(self, sample_count):
        value = torch.randn(sample_count, 3)
        label = torch.linspace(0.1, 0.9, sample_count)
        super().__init__(value, value, value, label)

    def __getitem__(self, index):
        video, audio, flow, label = super().__getitem__(index)
        return video, audio, flow, label, 0


class SharedQualityTests(unittest.TestCase):
    def test_joint_independent_prototypes_do_not_share_storage(self):
        objective = _objective("joint_independent")
        parameters = [
            objective.prototype_parameter(action)
            for action in objective.actions
        ]
        self.assertEqual(len({id(value) for value in parameters}), 4)
        self.assertEqual(
            len({value.data_ptr() for value in parameters}),
            4,
        )

    def test_hard_shared_uses_one_prototype_parameter(self):
        objective = _objective("hard_shared")
        parameters = [
            objective.prototype_parameter(action)
            for action in objective.actions
        ]
        self.assertTrue(all(
            value is parameters[0] for value in parameters[1:]
        ))

    def test_zero_residual_matches_hard_shared_loss_and_gradient(self):
        torch.manual_seed(7)
        hard = _objective("hard_shared")
        torch.manual_seed(7)
        residual = _objective("shared_residual")
        embedding = F.normalize(torch.randn(6, 8), dim=1)
        target = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])

        hard_parts = hard.loss_components("A", embedding, target)
        residual_parts = residual.loss_components(
            "A", embedding, target
        )
        hard_loss = (
            hard_parts["prototype_classification"]
            + 0.1 * hard_parts["prototype_order"]
        )
        residual_loss = (
            residual_parts["prototype_classification"]
            + 0.1 * residual_parts["prototype_order"]
        )

        _assert_close(
            residual.prototypes_for("A"), hard.prototypes_for("A")
        )
        _assert_close(residual_loss, hard_loss)
        hard_loss.backward()
        residual_loss.backward()
        _assert_close(
            residual.global_prototypes.grad,
            hard.global_prototypes.grad,
            rtol=2e-5,
            atol=2e-6,
        )
        _assert_close(
            residual.global_axis.grad,
            hard.global_axis.grad,
            rtol=2e-5,
            atol=2e-6,
        )
        self.assertGreater(
            residual.residual_raw.grad.abs().sum().item(), 0.0
        )

    def test_every_action_produces_global_prototype_gradient(self):
        objective = _objective("hard_shared")
        for action in objective.actions:
            objective.zero_grad()
            embedding = F.normalize(torch.randn(5, 8), dim=1)
            target = torch.linspace(0.1, 0.9, 5)
            parts = objective.loss_components(
                action, embedding, target
            )
            loss = (
                parts["prototype_classification"]
                + 0.1 * parts["prototype_order"]
            )
            loss.backward()
            self.assertIsNotNone(objective.global_prototypes.grad)
            self.assertGreater(
                objective.global_prototypes.grad.norm().item(), 0.0
            )

    def test_action_order_has_only_roundoff_effect_on_one_update(self):
        torch.manual_seed(11)
        first = _objective("hard_shared")
        second = _objective("hard_shared")
        second.load_state_dict(first.state_dict())
        data = {
            action: (
                F.normalize(torch.randn(5, 8), dim=1),
                torch.linspace(0.1, 0.9, 5),
            )
            for action in first.actions
        }

        def update(objective, order):
            optimizer = torch.optim.SGD(objective.parameters(), lr=1e-3)
            optimizer.zero_grad()
            for action in order:
                parts = objective.loss_components(
                    action, data[action][0], data[action][1]
                )
                loss = (
                    parts["prototype_classification"]
                    + 0.1 * parts["prototype_order"]
                ) / len(order)
                loss.backward()
            optimizer.step()

        update(first, first.actions)
        update(second, tuple(reversed(second.actions)))
        for name, value in first.state_dict().items():
            _assert_close(
                value, second.state_dict()[name], rtol=1e-6, atol=1e-7
            )

    def test_bounded_residual_norm_never_exceeds_rho(self):
        objective = _objective("shared_residual")
        with torch.no_grad():
            objective.residual_raw.normal_(mean=0.0, std=100.0)
        magnitudes = torch.norm(
            objective.bounded_residuals(), p=2, dim=-1
        )
        self.assertLessEqual(
            magnitudes.max().item(), objective.residual_rho + 1e-6
        )

    def test_parameter_counts_are_mode_specific(self):
        self.assertEqual(
            _objective("joint_independent").quality_parameter_count(),
            4 * 4 * 8 + 4 * 8,
        )
        self.assertEqual(
            _objective("hard_shared").quality_parameter_count(),
            4 * 8 + 8,
        )
        self.assertEqual(
            _objective("shared_residual").quality_parameter_count(),
            4 * 8 + 8 + 4 * 4 * 8,
        )

    def test_relation_loss_matches_distances_not_coordinates(self):
        objective = _objective(
            "joint_independent", actions=("A", "B"), dim=4
        )
        first = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-0.6, 0.8, 0.0, 0.0],
        ])
        rotated = torch.stack([
            first[:, 2], first[:, 3], first[:, 0], first[:, 1]
        ], dim=1)
        with torch.no_grad():
            objective.private_prototypes["A"].copy_(first)
            objective.private_prototypes["B"].copy_(rotated)
        _assert_close(
            objective.cross_action_relation_loss(), torch.tensor(0.0)
        )
        self.assertFalse(torch.allclose(
            objective.prototypes_for("A"),
            objective.prototypes_for("B"),
        ))

    def test_relation_loss_detects_profile_difference_and_has_gradients(self):
        objective = _objective("joint_independent")
        base = torch.zeros(4, 8)
        base[range(4), range(4)] = 1.0
        with torch.no_grad():
            for action in objective.actions:
                objective.private_prototypes[action].copy_(base)
            objective.private_prototypes["D"][1].copy_(
                torch.tensor([1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            )
        relation = objective.cross_action_relation_loss()
        self.assertGreater(relation.item(), 0.0)
        relation.backward()
        for action in objective.actions:
            gradient = objective.private_prototypes[action].grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.norm().item(), 0.0)

    def test_relation_diagnostics_avoid_cross_action_cosine(self):
        diagnostics = _objective("joint_independent").diagnostics()
        self.assertEqual(
            tuple(diagnostics["adjacent_distances"].shape), (4, 3)
        )
        self.assertEqual(
            tuple(diagnostics["adjacent_distance_variance"].shape),
            (3,),
        )
        self.assertIn("prototype_collapse_flags", diagnostics)
        self.assertNotIn("same_grade_action_cosine", diagnostics)

    def test_common_checkpoint_round_trip_preserves_predictions(self):
        actions = ("A", "B")
        objective = _objective(
            "shared_residual", actions=actions, dim=8
        )
        system = JointQualitySystem(
            {action: ToyQualityModel() for action in actions},
            objective,
        )
        optimizer = torch.optim.AdamW(system.parameters(), lr=1e-3)
        inputs = {"V": torch.randn(4, 3)}
        system.eval()
        before = {
            action: system.forward_action(action, inputs)[0].detach().clone()
            for action in actions
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "common.pt")
            save_joint_checkpoint(
                path,
                system,
                optimizer,
                scheduler=None,
                epoch=0,
                global_step=3,
                best_metrics={"macro_coef": 1.0},
                histories={},
            )
            with torch.no_grad():
                for parameter in system.parameters():
                    parameter.add_(torch.randn_like(parameter))
            load_joint_checkpoint(
                path, system, optimizer, restore_rng=False
            )
        system.eval()
        after = {
            action: system.forward_action(action, inputs)[0].detach()
            for action in actions
        }
        for action in actions:
            _assert_close(before[action], after[action])

    def test_cpu_synthetic_balanced_joint_step(self):
        actions = ("A", "B", "C", "D")
        system = JointQualitySystem(
            {action: ToyQualityModel() for action in actions},
            _objective("hard_shared", actions=actions, dim=8),
        )
        optimizer = torch.optim.SGD(system.parameters(), lr=1e-3)
        loaders = {
            action: DataLoader(
                ToyAQADataset(4 + index), batch_size=2, shuffle=False
            )
            for index, action in enumerate(actions)
        }
        result = train_joint_epoch(
            system,
            optimizer,
            loaders,
            actions,
            prototype_weight=1e-4,
            order_scale=0.1,
        )
        self.assertEqual(
            result["steps"], max(len(loader) for loader in loaders.values())
        )
        ratios = []
        for action in actions:
            action_result = result["actions"][action]
            self.assertGreater(
                action_result["prototype_gradient_norm"], 0.0
            )
            ratios.append(action_result["gradient_contribution_ratio"])
        self.assertAlmostEqual(sum(ratios), 1.0, places=6)

    def test_cpu_relation_joint_step_reports_relation_gradients(self):
        actions = ("A", "B", "C", "D")
        system = JointQualitySystem(
            {action: ToyQualityModel() for action in actions},
            _objective("joint_independent", actions=actions, dim=8),
        )
        optimizer = torch.optim.SGD(system.parameters(), lr=1e-3)
        loaders = {
            action: DataLoader(
                ToyAQADataset(4), batch_size=2, shuffle=False
            )
            for action in actions
        }
        result = train_joint_epoch(
            system,
            optimizer,
            loaders,
            actions,
            prototype_weight=1e-4,
            order_scale=0.1,
            relation_weight=1e-4,
        )
        self.assertGreater(result["cross_action_relation"], 0.0)
        for action in actions:
            self.assertGreater(
                result["actions"][action][
                    "relation_gradient_norm"
                ],
                0.0,
            )

    def test_zero_relation_weight_preserves_joint_update(self):
        actions = ("A", "B", "C", "D")
        torch.manual_seed(31)
        first = JointQualitySystem(
            {action: ToyQualityModel() for action in actions},
            _objective("joint_independent", actions=actions, dim=8),
        )
        second = JointQualitySystem(
            {action: ToyQualityModel() for action in actions},
            _objective("joint_independent", actions=actions, dim=8),
        )
        second.load_state_dict(first.state_dict())
        loaders = {
            action: DataLoader(
                ToyAQADataset(4), batch_size=2, shuffle=False
            )
            for action in actions
        }
        first_optimizer = torch.optim.SGD(first.parameters(), lr=1e-3)
        second_optimizer = torch.optim.SGD(second.parameters(), lr=1e-3)
        train_joint_epoch(
            first, first_optimizer, loaders, actions,
            prototype_weight=1e-4, order_scale=0.1,
        )
        train_joint_epoch(
            second, second_optimizer, loaders, actions,
            prototype_weight=1e-4, order_scale=0.1,
            relation_weight=0.0,
        )
        for name, value in first.state_dict().items():
            _assert_close(
                value, second.state_dict()[name],
                rtol=0.0, atol=0.0,
            )

    @staticmethod
    def _build_small_pamfn(quality_embedding_only=False):
        from models.pamfn import BaseModel, PAMFN

        def load_branch(path):
            if "_rgb_" in path:
                modality = "V"
            elif "_flow_" in path:
                modality = "F"
            else:
                modality = "A"
            return BaseModel(
                in_dim=8,
                model_dim=4,
                drop_rate=0.0,
                modality=modality,
            )

        with mock.patch("models.pamfn._torch_load", side_effect=load_branch):
            return PAMFN(
                model_dim=4,
                fc_drop=0.0,
                fc_r=1,
                feat_drop=0.0,
                K=2,
                ms_heads=1,
                cm_heads=1,
                ckpt_dir="unused",
                rgb_ckpt_name="rgb",
                flow_ckpt_name="flow",
                audio_ckpt_name="audio",
                dataset_name="Ball",
                quality_embedding_only=quality_embedding_only,
                ordinal_quality_thresholds=(0.25, 0.5, 0.75),
                ordinal_prototype_dim=8,
            )

    def test_legacy_default_state_and_output_are_unchanged(self):
        torch.manual_seed(17)
        default_model = self._build_small_pamfn()
        torch.manual_seed(17)
        explicit_model = self._build_small_pamfn(
            quality_embedding_only=False
        )
        self.assertEqual(
            tuple(default_model.state_dict()),
            tuple(explicit_model.state_dict()),
        )
        self.assertFalse(hasattr(default_model, "quality_projector"))
        default_model.eval()
        explicit_model.eval()
        model_input = {
            modality: torch.randn(2, 8, 8)
            for modality in ("V", "F", "A")
        }
        torch.manual_seed(23)
        default_output = default_model(model_input)
        torch.manual_seed(23)
        explicit_output = explicit_model(model_input)
        _assert_close(
            default_output[0], explicit_output[0]
        )
        self.assertEqual(default_output[1].keys(), explicit_output[1].keys())
        self.assertNotIn("quality_embedding", default_output[1])

    def test_zero_prototype_weight_recovers_mse_base_objective(self):
        model = self._build_small_pamfn()
        prediction = torch.tensor([[0.2], [0.8]])
        target = torch.tensor([0.1, 0.9])
        components = model.call_training_loss_components(
            prediction, target
        )
        self.assertEqual(set(components), {"score_mse", "objective"})
        _assert_close(
            components["objective"], model.call_loss(prediction, target)
        )


if __name__ == "__main__":
    unittest.main()
