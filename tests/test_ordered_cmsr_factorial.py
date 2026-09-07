import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

from pipeline_cmsr_score_priority import (
    _base_model_config,
    _factorial_method,
    _quality_signature,
    _stage_c_system,
    combine_shared_gradients,
)
from tools.summarize_ordered_cmsr_factorial import (
    METHODS,
    TASKS,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]


class ModeTest(unittest.TestCase):
    def test_four_factorial_cells(self):
        off = {"ordered": False}
        on = {"ordered": True}
        self.assertEqual(_factorial_method("score_only", off), "base")
        self.assertEqual(_factorial_method("score_only", on), "ordered")
        self.assertEqual(_factorial_method("norm_cap", off), "cmsr")
        self.assertEqual(
            _factorial_method("norm_cap", on), "ordered_cmsr"
        )

    def test_quality_signature_is_explicit(self):
        config = {
            "model_conf": {
                "ordinal_prototype_weight": 1e-4,
                "ordinal_prototype_dim": 128,
                "ordinal_prototype_temperature": 0.1,
                "ordinal_prototype_order_margin": 0.1,
                "ordinal_prototype_order_scale": 0.1,
            }
        }
        signature = _quality_signature(config)
        self.assertTrue(signature["ordered"])
        self.assertEqual(signature["prototype_dim"], 128)
        self.assertAlmostEqual(signature["prototype_weight"], 1e-4)

    def test_base_config_does_not_mutate_ordered_config(self):
        ordered = {
            "model_conf": {
                "ordinal_grade_weight": 0.0,
                "ordinal_coral_weight": 0.0,
                "ordinal_prototype_weight": 1e-4,
                "ordinal_quality_thresholds": (0.2, 0.5, 0.8),
            }
        }
        base = _base_model_config(ordered)
        self.assertAlmostEqual(
            ordered["model_conf"]["ordinal_prototype_weight"], 1e-4
        )
        self.assertEqual(base["model_conf"]["ordinal_prototype_weight"], 0.0)
        self.assertEqual(base["model_conf"]["ordinal_quality_thresholds"], ())

    def test_score_only_returns_score_gradient_exactly(self):
        score = [torch.tensor([1.0, -2.0])]
        combined, recovery, diagnostic = combine_shared_gradients(
            score, [None], "score_only"
        )
        self.assertTrue(torch.equal(combined[0], score[0]))
        self.assertTrue(torch.equal(recovery[0], torch.zeros_like(score[0])))
        self.assertEqual(diagnostic["used"]["recovery_norm"], 0.0)

    def test_cli_exposes_only_factorial_modes_needed(self):
        source = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn(
            'choices=("score_only", "joint", "pcgrad", "norm_cap", "spca")',
            source,
        )
        self.assertIn('("score_only", "norm_cap")', source)

    def test_ordered_system_preserves_common_state_and_global_rng(self):
        class Pamfn(nn.Module):
            def __init__(self, ordered):
                super().__init__()
                self.common = nn.Parameter(torch.tensor([3.0]))
                if ordered:
                    self.quality_prototypes = nn.Parameter(torch.randn(4, 2))
                    self.quality_axis = nn.Parameter(torch.randn(2))
                    self.quality_projector = nn.Linear(2, 2)
                    self.register_buffer(
                        "ordinal_thresholds", torch.tensor([0.2, 0.5, 0.8])
                    )

        class System(nn.Module):
            def __init__(self, ordered):
                super().__init__()
                self.pamfn = Pamfn(ordered)
                self.recovery = nn.Parameter(torch.tensor([5.0]))

        base = System(False)
        config = {
            "model_conf": {
                "dataset_name": "Ball",
                "ordinal_prototype_weight": 1e-4,
            }
        }
        before = torch.get_rng_state().clone()
        with mock.patch(
                "pipeline_cmsr_score_priority._system_at_state",
                return_value=base), mock.patch(
                "pipeline_cmsr_score_priority.build_model",
                return_value=object()), mock.patch(
                "pipeline_cmsr_score_priority.CMSRPretrainer",
                side_effect=lambda *_: System(True)):
            ordered = _stage_c_system(config, {}, 0, {})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(ordered.pamfn.common, base.pamfn.common))
        self.assertTrue(torch.equal(ordered.recovery, base.recovery))

    def test_ordered_final_state_reloads_without_entering_base_layout(self):
        class Pamfn(nn.Module):
            def __init__(self, ordered):
                super().__init__()
                self.common = nn.Parameter(torch.tensor([3.0]))
                if ordered:
                    self.quality_prototypes = nn.Parameter(torch.randn(4, 2))
                    self.quality_axis = nn.Parameter(torch.randn(2))
                    self.quality_projector = nn.Linear(2, 2)
                    self.register_buffer(
                        "ordinal_thresholds", torch.tensor([0.2, 0.5, 0.8])
                    )

        class System(nn.Module):
            def __init__(self, ordered):
                super().__init__()
                self.pamfn = Pamfn(ordered)
                self.recovery = nn.Parameter(torch.tensor([5.0]))

        base = System(False)
        final_pamfn = Pamfn(True)
        with torch.no_grad():
            final_pamfn.quality_axis.fill_(9.0)
        final_state = final_pamfn.state_dict()
        config = {
            "model_conf": {
                "dataset_name": "Ball",
                "ordinal_prototype_weight": 1e-4,
            }
        }
        with mock.patch(
                "pipeline_cmsr_score_priority._system_at_state",
                return_value=base) as builder, mock.patch(
                "pipeline_cmsr_score_priority.build_model",
                return_value=object()), mock.patch(
                "pipeline_cmsr_score_priority.CMSRPretrainer",
                side_effect=lambda *_: System(True)):
            restored = _stage_c_system(config, {}, 0, final_state)
        passed_state = builder.call_args.args[2]
        self.assertNotIn("quality_axis", passed_state)
        self.assertTrue(torch.equal(
            restored.pamfn.quality_axis,
            final_state["quality_axis"],
        ))

    def test_base_system_uses_historical_builder_directly(self):
        expected = object()
        config = {"model_conf": {"ordinal_prototype_weight": 0.0}}
        with mock.patch(
                "pipeline_cmsr_score_priority._system_at_state",
                return_value=expected) as builder:
            actual = _stage_c_system(config, {"state": 1}, 2, {"pamfn": 1})
        self.assertIs(actual, expected)
        builder.assert_called_once_with(
            config, {"state": 1}, {"pamfn": 1}
        )


class SummaryTest(unittest.TestCase):
    @staticmethod
    def _write_cell(root, seed, task, method, coefficient, collapse=False):
        mode = "norm_cap" if "cmsr" in method else "score_only"
        payload = {
            "task": task,
            "seed": seed,
            "mode": mode,
            "factorial_method": method,
            "best_coef": coefficient,
            "best_avg_coef": coefficient - 1.0,
            "same_checkpoint": {
                "mse": 0.01,
                "score_collapse": collapse,
            },
            "common_initial_pamfn_hash": "common",
            "supervised_data_trace_hash": "data",
        }
        path = root / "seed{}".format(seed) / task / method
        path.mkdir(parents=True, exist_ok=True)
        (path / "stage_c_result.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def _write_task(self, root, seed, task, combined_advantage):
        values = {
            "base": 80.0,
            "ordered": 81.0,
            "cmsr": 80.5,
            "ordered_cmsr": 81.0 + combined_advantage,
        }
        for method in METHODS:
            self._write_cell(root, seed, task, method, values[method])
        task_root = root / "seed{}".format(seed) / task
        factorial = {
            "factorial_interaction": (
                values["ordered_cmsr"]
                - values["ordered"]
                - values["cmsr"]
                + values["base"]
            )
        }
        (task_root / "factorial_result.json").write_text(
            json.dumps(factorial), encoding="utf-8"
        )

    def test_success_gate_requires_advantage_over_best_single(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            report = Path(temporary) / "reports"
            for seed in (0, 1, 2):
                for task in TASKS:
                    self._write_task(root, seed, task, 0.4)
            result = summarize(root, report, [0, 1, 2])
            self.assertEqual(
                result["decision"], "ORDERED_CMSR_COMPLEMENTARITY_PASS"
            )

    def test_no_gain_over_best_single_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            report = Path(temporary) / "reports"
            for seed in (0, 1, 2):
                for task in TASKS:
                    self._write_task(root, seed, task, -0.1)
            result = summarize(root, report, [0, 1, 2])
            self.assertEqual(
                result["decision"], "ORDERED_CMSR_COMPLEMENTARITY_FAIL"
            )

    def test_missing_cell_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = summarize(
                Path(temporary) / "results",
                Path(temporary) / "reports",
                [0, 1, 2],
            )
            self.assertEqual(
                result["decision"], "ORDERED_CMSR_FACTORIAL_INCOMPLETE"
            )


if __name__ == "__main__":
    unittest.main()
