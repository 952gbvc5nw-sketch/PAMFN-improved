import tempfile
import unittest
import json
import sys
from argparse import Namespace
from pathlib import Path

from tools.run_oq_stcm_stage_a_task import (
    METHODS,
    method_args,
    parse_evaluation_log,
    parse_training_log,
    recover_completed_training,
)
from tools.summarize_oq_stcm_stage_a import ACTIONS, build_gate


class StageAParsingTest(unittest.TestCase):
    @staticmethod
    def legacy_log(epochs):
        lines = []
        for epoch in range(epochs):
            coefficient = 70.0 + epoch * 0.01
            lines.append(
                f"Epoch[{epoch}/{epochs}] Time: 1.0/2.0 "
                "Loss 0.2000/1.5000 Objective 0.2000 "
                f"Avg_loss 1.50/1.50 Coef 0.50/{coefficient:.2f} "
                "TestStd 0.100000 Avg_coef 70.00/70.00 "
                f"BestCoef {coefficient:.2f} BestLoss 1.50"
            )
        lines.extend([
            "evaluation diagnostics: nan coef epochs=0",
            "best avg coef: 0.7000 best coef: 0.7019 "
            "min avg loss: 0.015000 min loss: 0.015000 "
            "coef of saved model: 0.7019",
        ])
        return "\n".join(lines) + "\n"

    def test_method_matrix(self):
        self.assertEqual(len(METHODS), 6)
        self.assertEqual(method_args("base"), [])
        self.assertIn("dense", method_args("dense"))
        self.assertIn("sparse", method_args("sparse"))
        self.assertIn(
            "ordered_quality_sparse", method_args("oq_stcm")
        )
        self.assertIn(
            "--ordinal_prototype_weight", method_args("ordered")
        )

    def test_training_and_checkpoint_log_parse(self):
        text = """
Epoch[0/2] Time: 1.0/2.0 Loss 0.2000/1.5000 Objective 0.2000 CueSupport 0.500/0.400 Overlap 0.200 Residual 0.0100 QSep 0.3000 Guide 0.000 Avg_loss 1.50/1.50 Coef 0.50/70.00 TestStd 0.100000 Avg_coef 70.00/70.00 BestCoef 70.00 BestLoss 1.50
Epoch[1/2] Time: 1.0/2.0 Loss 0.1000/1.2000 Objective 0.1000 CueSupport 0.400/0.300 Overlap 0.100 Residual 0.0200 QSep 0.4000 Guide 1.000 Avg_loss 1.35/1.35 Coef 0.60/72.00 TestStd 0.110000 Avg_coef 71.00/71.00 BestCoef 72.00 BestLoss 1.20
evaluation diagnostics: nan coef epochs=0
best avg coef: 0.7100 best coef: 0.7200 min avg loss: 0.013500 min loss: 0.012000 coef of saved model: 0.7200
"""
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.log"
            evaluation = Path(directory) / "eval.log"
            train.write_text(text, encoding="utf-8")
            evaluation.write_text(
                "Coef: 0.7200 Loss: 0.012000\n", encoding="utf-8"
            )
            metrics = parse_training_log(train)
            metrics.update(parse_evaluation_log(evaluation))
        self.assertEqual(metrics["best_coef"], 72.0)
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["checkpoint_coef"], 72.0)
        self.assertEqual(metrics["best_epoch_cue"]["cue_guidance"], 1.0)

    def test_recovers_finished_training_despite_stochastic_retest(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "Ribbon" / "base"
            run_dir.mkdir(parents=True)
            (run_dir / "best_coef.pt").write_bytes(b"checkpoint")
            (run_dir / "train.log").write_text(
                self.legacy_log(20), encoding="utf-8"
            )
            (run_dir / "checkpoint_eval.log").write_text(
                "Coef: 0.6500 Loss: 0.020000\n", encoding="utf-8"
            )
            (run_dir / "run_manifest.json").write_text(
                json.dumps({
                    "action": "Ribbon",
                    "seed": 0,
                    "method": "base",
                    "git_commit": "old",
                    "started_at": "then",
                    "train_command": [sys.executable, "main.py"],
                }) + "\n",
                encoding="utf-8",
            )
            args = Namespace(action="Ribbon", seed=0, gpu="2")
            result = recover_completed_training(
                args=args,
                repo=Path(directory),
                run_dir=run_dir,
                common=[],
                specific=[],
                finalizer_commit="new",
                fingerprint="same-source",
            )
        self.assertIsNotNone(result)
        self.assertFalse(result["checkpoint_retest_matches_online"])
        self.assertEqual(result["training_git_commit"], "old")
        self.assertEqual(result["finalizer_git_commit"], "new")
        self.assertEqual(result["formal_metric_source"], (
            "online_legacy_best_epoch"
        ))


class StageAGateTest(unittest.TestCase):
    @staticmethod
    def make_runs(oq_gain=1.0):
        runs = {}
        values = {
            "base": (70.0, 69.0, 0.0100),
            "dense": (70.1, 69.1, 0.0100),
            "sparse": (70.4, 69.2, 0.0100),
            "ordered": (70.3, 69.3, 0.0100),
            "ordered_sparse_unguided": (70.5, 69.4, 0.0100),
            "oq_stcm": (70.0 + oq_gain, 69.0 + oq_gain, 0.0101),
        }
        for action in ACTIONS:
            for method in METHODS:
                best, average, mse = values[method]
                runs[(action, method)] = {
                    "best_coef": best,
                    "best_avg_coef": average,
                    "formal_mse_at_best_coef": mse,
                    "prediction_std_ratio": 1.0,
                }
        return runs

    def test_passing_gate(self):
        gate = build_gate(self.make_runs(), {"source_fingerprint": "abc"})
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["decision"], "OQ_STCM_STAGE_A_PASS")

    def test_rejects_no_gain(self):
        gate = build_gate(
            self.make_runs(oq_gain=0.0),
            {"source_fingerprint": "abc"},
        )
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["decision"], "OQ_STCM_STAGE_A_REJECT")


if __name__ == "__main__":
    unittest.main()
