import unittest

import numpy as np
import torch

from tools.analyze_quality_uncertainty import analyze_action
from tools.export_quality_uncertainty import (
    boundary_statistics,
    uncertainty_statistics,
)


class QualityUncertaintyTests(unittest.TestCase):
    def test_uniform_probabilities_have_maximum_entropy(self):
        embedding = torch.tensor([[1.0, 0.0]])
        prototypes = torch.tensor([
            [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]
        ])
        result = uncertainty_statistics(embedding, prototypes, 0.1)
        self.assertAlmostEqual(
            result["normalized_entropy"].item(), 1.0, places=6
        )
        self.assertAlmostEqual(result["prototype_margin"].item(), 0.0)

    def test_confident_probability_has_low_entropy_and_high_margin(self):
        embedding = torch.tensor([[1.0, 0.0]])
        prototypes = torch.tensor([
            [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]
        ])
        result = uncertainty_statistics(embedding, prototypes, 0.1)
        self.assertLess(result["normalized_entropy"].item(), 0.01)
        self.assertGreater(result["prototype_margin"].item(), 0.99)
        self.assertEqual(result["predicted_grade"].item(), 0)

    def test_boundary_distance_and_grade_are_correct(self):
        labels = torch.tensor([0.10, 0.26, 0.51, 0.90])
        grade, distance, normalized = boundary_statistics(
            labels, (0.25, 0.50, 0.75)
        )
        self.assertTrue(torch.equal(grade, torch.tensor([0, 1, 2, 3])))
        self.assertTrue(torch.allclose(
            distance, torch.tensor([0.15, 0.01, 0.01, 0.15]), atol=1e-6
        ))
        self.assertTrue(torch.isfinite(normalized).all())

    def test_analyzer_detects_synthetic_uncertainty_signal(self):
        rng = np.random.RandomState(3)
        count = 160
        uncertainty = np.linspace(0.0, 1.0, count)
        error = 0.01 + 0.20 * uncertainty + rng.normal(0.0, 0.005, count)
        label = np.linspace(0.1, 0.9, count)
        prediction = label + error
        values = {
            "label": label,
            "prediction": prediction,
            "absolute_error": np.abs(error),
            "normalized_entropy": uncertainty,
            "max_probability": 1.0 - uncertainty * 0.5,
            "prototype_margin": 1.0 - uncertainty,
            "boundary_distance": 1.0 - uncertainty,
            "normalized_boundary_distance": 1.0 - uncertainty,
        }
        result = analyze_action("TES", values, bootstrap=100, seed=0)
        self.assertTrue(result["passes"])
        self.assertTrue(result["primary_entropy_supported"])


if __name__ == "__main__":
    unittest.main()
