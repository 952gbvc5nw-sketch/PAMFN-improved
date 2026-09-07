import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.build_cmsr_historical_audit_ids import select_audit_ids
from tools.summarize_cmsr_historical_revalidation import (
    TASKS,
    fisher_mean_percent,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "manifests" / "cmsr_historical_5of6_seed0.json"


class HistoricalReferenceTest(unittest.TestCase):
    def test_frozen_reference_is_the_five_of_six_run(self):
        payload = json.loads(REFERENCE.read_text(encoding="utf-8"))
        base = [payload["results"][task]["base_best_coef"] for task in TASKS]
        norm = [
            payload["results"][task]["norm_cap_best_coef"] for task in TASKS
        ]
        self.assertAlmostEqual(np.mean(base), payload["macro"]["base_best_coef"])
        self.assertAlmostEqual(
            np.mean(norm), payload["macro"]["norm_cap_best_coef"]
        )
        self.assertEqual(sum(n > b for n, b in zip(norm, base)), 5)
        self.assertAlmostEqual(
            np.mean(norm) - np.mean(base), payload["macro"]["best_coef_delta"]
        )

    def test_fisher_mean_is_on_percentage_scale(self):
        value = fisher_mean_percent([50.0, 60.0, 70.0])
        self.assertGreater(value, 60.0)
        self.assertLess(value, 61.0)


class AuditIdTest(unittest.TestCase):
    def test_audit_selection_is_deterministic_and_balanced(self):
        rows = [("sample_{:03d}".format(i), i / 40.0) for i in range(40)]
        thresholds, selected = select_audit_ids(reversed(rows))
        self.assertEqual(len(selected), 32)
        self.assertEqual(len(set(selected)), 32)
        self.assertEqual(selected, select_audit_ids(rows)[1])
        self.assertEqual(len(thresholds), 3)


class SummaryTest(unittest.TestCase):
    def _write_result(self, path, task, seed, method, coef, avg):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task": task,
            "seed": seed,
            "mode": "none" if method == "base" else "norm_cap",
            "best_coef": coef,
            "best_avg_coef": avg,
            "same_checkpoint": {
                "mse": 0.01,
                "mae": 0.08,
                "prediction_std": 0.1,
                "ground_truth_std": 0.1,
                "score_collapse": False,
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_three_seed_stable_decision(self):
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            output = Path(temporary) / "reports"
            for seed in (0, 1, 2):
                for task in TASKS:
                    historical = reference["results"][task]
                    base = historical["base_best_coef"]
                    norm = historical["norm_cap_best_coef"]
                    if seed:
                        norm = base + 0.8
                    self._write_result(
                        root / "seed{}".format(seed) / task / "base"
                        / "stage_a_result.json",
                        task, seed, "base", base,
                        historical["base_best_avg_coef"],
                    )
                    self._write_result(
                        root / "seed{}".format(seed) / task / "norm_cap"
                        / "stage_c_result.json",
                        task, seed, "norm_cap", norm,
                        historical["base_best_avg_coef"] + 0.2,
                    )
            result = summarize(root, output, [0, 1, 2], REFERENCE)
            self.assertEqual(
                result["decision"],
                "CMSR_HISTORICAL_SIGNAL_REPRODUCED_AND_STABLE",
            )
            self.assertTrue(result["complete"])

    def test_extra_seed_report_does_not_claim_seed0_reproduction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "results"
            output = Path(temporary) / "reports"
            reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
            for seed in (42, 3407):
                for task in TASKS:
                    historical = reference["results"][task]
                    base = historical["base_best_coef"]
                    self._write_result(
                        root / "seed{}".format(seed) / task / "base"
                        / "stage_a_result.json",
                        task, seed, "base", base,
                        historical["base_best_avg_coef"],
                    )
                    self._write_result(
                        root / "seed{}".format(seed) / task / "norm_cap"
                        / "stage_c_result.json",
                        task, seed, "norm_cap", base + 0.8,
                        historical["base_best_avg_coef"] + 0.2,
                    )
            result = summarize(root, output, [42, 3407], REFERENCE)
            self.assertEqual(
                result["decision"], "CMSR_HISTORICAL_EXTRA_SEEDS_COMPLETE"
            )
            self.assertFalse(result["historical_seed0_score_pattern_reproduced"])
            self.assertEqual(result["requested_seeds"], [42, 3407])


if __name__ == "__main__":
    unittest.main()
