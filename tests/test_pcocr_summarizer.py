import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
METHODS = ("ordered", "npair", "fixed", "pcocr")


class PCOCRSummarizerTest(unittest.TestCase):
    def test_complete_scientific_nogo_exits_zero_and_writes_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "results"
            output = base / "reports" / "pcocr" / "stage_a"
            for task in TASKS:
                task_root = root / task
                task_root.mkdir(parents=True)
                (task_root / "fairness_gate.json").write_text(
                    json.dumps({
                        "task": task,
                        "initial_model_hash_equal": True,
                        "initial_pamfn_hash_equal": True,
                        "quality_projector_hash_equal": True,
                        "prototype_hash_equal": True,
                        "axis_hash_equal": True,
                        "train_order_hash_equal": True,
                        "crop_trace_hash_equal": True,
                        "evaluation_rng_hash_equal": True,
                        "passed": True,
                    }), encoding="utf-8",
                )
                for method in METHODS:
                    destination = task_root / method
                    destination.mkdir()
                    history_path = destination / "history.jsonl"
                    records = []
                    for epoch in range(20):
                        components = {}
                        if method != "ordered":
                            components = {
                                "ordinal_contrastive": 1.0 - 0.03 * epoch,
                                "weighted_contrastive": 1e-4,
                                "contrastive_warmup": min(1.0, (epoch + 1) / 2),
                                "valid_anchor_ratio": 1.0,
                                "active_hinge_ratio": 0.5,
                                "triplet_count": 10,
                                "empty_contrastive_batch": 0,
                                "prototype_margin_fallback": 0,
                                "margin_difference_normalized": (
                                    0.1 if method == "pcocr" else 0.0
                                ),
                                "margin_min": 0.0,
                                "margin_mean": 0.1,
                                "margin_max": 0.3,
                                "prototype_position_span": 1.0,
                            }
                        records.append({
                            "epoch": epoch,
                            "train_time": 1.0,
                            "components": components,
                        })
                    history_path.write_text(
                        "".join(json.dumps(row) + "\n" for row in records),
                        encoding="utf-8",
                    )
                    mechanism_path = destination / "mechanism.json"
                    mechanism_path.write_text(json.dumps({
                        "embedding_mean_dimension_std": 0.02,
                        "embedding_min_dimension_std": 0.01,
                        "mean_off_diagonal_cosine": 0.5,
                        "grade_gap_distance_spearman": 0.5,
                        "same_grade_mean_similarity": 0.8,
                        "gap1_mean_similarity": 0.6,
                        "gap2_mean_similarity": 0.4,
                        "gap3_mean_similarity": 0.2,
                        "d_margin": 0.1 if method == "pcocr" else 0.0,
                        "prototype_margin_fallback": False,
                    }), encoding="utf-8")
                    (destination / "run_result.json").write_text(
                        json.dumps({
                            "task": task, "seed": 0, "method": method,
                            "best_coef": 80.0,
                            "best_avg_coef": 79.0,
                            "min_mse": 0.01,
                            "min_avg_mse": 0.02,
                            "checkpoint_coef": 80.0,
                            "checkpoint_mse": 0.01,
                            "checkpoint_mae": 0.05,
                            "checkpoint_signed_bias": 0.0,
                            "checkpoint_prediction_mean": 0.6,
                            "checkpoint_prediction_std": 0.1,
                            "checkpoint_prediction_min": 0.3,
                            "checkpoint_prediction_max": 0.9,
                            "checkpoint_ground_truth_mean": 0.6,
                            "checkpoint_ground_truth_std": 0.1,
                            "checkpoint_std_ratio": 1.0,
                            "checkpoint_score_collapse": False,
                            "diagnostics": str(history_path),
                            "mechanism_metrics": str(mechanism_path),
                        }), encoding="utf-8",
                    )
            completed = subprocess.run([
                sys.executable, "tools/summarize_pcocr_stage_a.py",
                "--root", str(root), "--output_dir", str(output),
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            decision = json.loads(
                (output / "final_decision.json").read_text(encoding="utf-8")
            )
            self.assertEqual(decision["decision"], "PCOCR_SCREEN_FAIL")
            for filename in (
                "stage_a_per_task.csv", "stage_a_macro.csv",
                "stage_a_best_avg.csv", "stage_a_paired_differences.csv",
                "same_checkpoint_mse.csv", "collapse_summary.csv",
                "contrastive_loss_history.csv", "prototype_margin_history.csv",
                "margin_adaptation.csv", "embedding_geometry.csv",
                "grade_gap_similarity.csv", "mechanism_gate.json",
                "performance_gate.json", "final_decision.md",
            ):
                self.assertTrue((output / filename).exists(), filename)


if __name__ == "__main__":
    unittest.main(verbosity=2)
