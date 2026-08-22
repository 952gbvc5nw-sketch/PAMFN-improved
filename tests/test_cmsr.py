import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from models.cmsr import (
    CMSRPretrainer,
    cosine_recovery_loss,
    deterministic_segment_mask,
    final_mask_to_input,
    final_valid_mask,
    masked_average_pool,
    shuffle_other_modalities,
)
from models.pamfn import BaseModel, PAMFN
from pipeline import train_loop
from pipeline_cmsr import (
    _build_pretrain_loader,
    _load_checkpoint,
    _same_checkpoint_metrics,
)
from tools.summarize_cmsr_mechanism import TASKS, compute_gate
from utils.reproducibility import state_dict_sha256


def small_pamfn(seed=0):
    torch.manual_seed(seed)

    def branch(path):
        if "_rgb_" in path:
            return BaseModel(8, 4, 0.0, modality="V")
        if "_flow_" in path:
            return BaseModel(6, 4, 0.0, modality="F")
        return BaseModel(5, 4, 0.0, modality="A")

    with mock.patch("models.pamfn._torch_load", side_effect=branch):
        return PAMFN(
            model_dim=4, fc_drop=0.0, fc_r=1, feat_drop=0.0,
            K=2, ms_heads=1, cm_heads=1, ckpt_dir="unused",
            rgb_ckpt_name="rgb", flow_ckpt_name="flow",
            audio_ckpt_name="audio", dataset_name="Ball",
        )


def inputs(batch=6, steps=12):
    return {
        "V": torch.randn(batch, steps, 8),
        "F": torch.randn(batch, steps, 6),
        "A": torch.randn(batch, steps, 5),
    }


class CMSRTests(unittest.TestCase):
    @staticmethod
    def mechanism_metrics(cmsr_loss=0.90, shuffle_loss=0.95,
                          variance_ratio=0.20):
        def condition(loss):
            return {
                "overall_loss": loss,
                "modalities": {
                    name: {
                        "loss": loss,
                        "variance_ratio": variance_ratio,
                    }
                    for name in ("V", "F", "A")
                },
            }
        return {
            task: {
                "temporal_recovery": {"aligned": condition(1.0)},
                "cmsr": {
                    "aligned": condition(cmsr_loss),
                    "temporal_shuffle": condition(shuffle_loss),
                    "cross_video_shuffle": condition(shuffle_loss),
                },
            }
            for task in TASKS
        }

    def test_mechanism_gate_passes_only_registered_thresholds(self):
        result = compute_gate(self.mechanism_metrics())
        self.assertEqual(result["decision"], "CMSR_MECHANISM_PASS")
        self.assertTrue(all(result["checks"].values()))

    def test_mechanism_gate_rejects_weak_cross_modal_gain(self):
        result = compute_gate(self.mechanism_metrics(cmsr_loss=0.98))
        self.assertEqual(result["decision"], "CMSR_MECHANISM_FAIL")
        self.assertFalse(result["checks"]["cmsr_vs_temporal_overall_5pct"])

    def test_pretrain_loader_is_constructed(self):
        dataset = torch.utils.data.TensorDataset(torch.arange(4))
        config = {
            "dataset_name": "Ball",
            "feat_dir": "unused",
            "rgb_feat": "rgb",
            "flow_feat": "flow",
            "audio_feat": "audio",
            "batch_size": 2,
            "num_workers": 0,
        }
        with mock.patch("pipeline_cmsr.AQADataset", return_value=dataset):
            loader = _build_pretrain_loader(config, seed=0, shuffle=False)
        self.assertEqual(len(loader), 2)

    def test_best_metrics_use_original_legacy_test_pass(self):
        class StochasticScorer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.5))

            def forward(self, value):
                base = value["V"].reshape(value["V"].shape[0], -1).mean(1)
                prediction = (self.weight * base + 0.01 * torch.rand_like(base))
                return prediction.unsqueeze(1), {}

            @staticmethod
            def call_loss(prediction, label, **kwargs):
                del kwargs
                return torch.mean((prediction.reshape(-1) - label.reshape(-1)) ** 2)

        rows = []
        for index in range(6):
            value = torch.full((4, 1), float(index + 1))
            rows.append((value, value, value, float(index) / 5.0, 0))
        loader = torch.utils.data.DataLoader(rows, batch_size=2, shuffle=False)
        model = StochasticScorer()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        observed = {}

        def capture(epoch, result):
            observed.update({
                "epoch": epoch,
                "predictions": list(result["predictions"]),
                "labels": list(result["labels"]),
            })

        with tempfile.TemporaryDirectory() as directory:
            results = train_loop(
                model, optimizer, None, loader, loader, 1,
                save_final_model=str(Path(directory) / "best.pt"),
                best_metric_callback=capture,
                log_func=lambda value: None,
            )
        metrics = _same_checkpoint_metrics(
            observed["predictions"], observed["labels"]
        )
        self.assertAlmostEqual(metrics["srcc"], results[1], places=12)

    def test_default_pamfn_has_no_cmsr_output(self):
        model = small_pamfn().eval()
        value = inputs()
        with torch.no_grad():
            prediction, information = model(value)
        self.assertEqual(tuple(prediction.shape), (6, 1))
        self.assertNotIn("cmsr_mixed_temporal", information)

    def test_initial_pamfn_hash_is_reproducible(self):
        self.assertEqual(
            state_dict_sha256(small_pamfn(7).state_dict()),
            state_dict_sha256(small_pamfn(7).state_dict()),
        )

    def test_target_embeddings_are_frozen(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr")
        self.assertTrue(all(
            not value.requires_grad
            for value in system.target_embeddings.parameters()
        ))

    def test_temporal_and_cmsr_parameter_counts_match(self):
        temporal = CMSRPretrainer(
            small_pamfn(), "temporal_masked_recovery"
        )
        cmsr = CMSRPretrainer(small_pamfn(), "cmsr")
        self.assertEqual(
            sum(value.numel() for value in temporal.parameters()),
            sum(value.numel() for value in cmsr.parameters()),
        )

    def test_mask_ratio_and_padding_rules(self):
        valid = torch.tensor([
            [1] * 12,
            [1] * 8 + [0] * 4,
        ], dtype=torch.bool)
        mask, _ = deterministic_segment_mask(
            valid, ["a", "b"], "Ball", 0, 2, 3
        )
        pooled = final_valid_mask(valid)
        self.assertEqual(mask.sum(dim=1).tolist(), [1, 1])
        self.assertFalse(torch.any(mask & ~pooled))

    def test_mask_is_mode_independent_and_reproducible(self):
        valid = torch.ones(2, 20, dtype=torch.bool)
        first, _ = deterministic_segment_mask(
            valid, ["a", "b"], "Ball", 0, 1, 4
        )
        second, _ = deterministic_segment_mask(
            valid, ["a", "b"], "Ball", 0, 1, 4
        )
        torch.testing.assert_close(first, second)

    def test_final_mask_maps_through_two_real_pools(self):
        final = torch.tensor([[False, True, False]])
        actual = final_mask_to_input(final, 14)
        expected = torch.tensor([[
            False, False, False, False,
            True, True, True, True,
            False, False, False, False,
            False, False,
        ]])
        torch.testing.assert_close(actual, expected)

    def test_masked_pool_ignores_padding(self):
        value = torch.tensor([[[1.0], [3.0], [5.0], [7.0], [99.0], [99.0], [99.0], [99.0]]])
        valid = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
        pooled, pooled_valid = masked_average_pool(value, valid)
        torch.testing.assert_close(pooled, torch.tensor([[[4.0], [0.0]]]))
        torch.testing.assert_close(
            pooled_valid, torch.tensor([[True, False]])
        )

    def test_recovery_loss_uses_only_selected_positions(self):
        prediction = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        mask = torch.tensor([[True, False]])
        self.assertEqual(
            float(cosine_recovery_loss(prediction, target, mask)), 0.0
        )

    def test_target_modality_rotation(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr").eval()
        value = inputs()
        valid = torch.ones(6, 12, dtype=torch.bool)
        with torch.no_grad():
            names = [
                system(value, valid, [str(i) for i in range(6)],
                       "Ball", 0, 0, index)["target_modality"]
                for index in range(3)
            ]
        self.assertEqual(names, ["V", "F", "A"])

    def test_temporal_hides_real_other_modalities(self):
        system = CMSRPretrainer(
            small_pamfn(), "temporal_masked_recovery"
        ).eval()
        captured = []
        handle = system.pamfn.model_f.stage1.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone())
        )
        with torch.no_grad():
            system(inputs(), torch.ones(6, 12, dtype=torch.bool),
                   [str(i) for i in range(6)], "Ball", 0, 0, 0,
                   target_modality="V")
        handle.remove()
        self.assertEqual(float(captured[0].abs().max()), 0.0)

    def test_cmsr_keeps_real_other_modalities(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr").eval()
        captured = []
        handle = system.pamfn.model_f.stage1.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone())
        )
        with torch.no_grad():
            system(inputs(), torch.ones(6, 12, dtype=torch.bool),
                   [str(i) for i in range(6)], "Ball", 0, 0, 0,
                   target_modality="V")
        handle.remove()
        self.assertGreater(float(captured[0].abs().max()), 0.0)

    def test_recovery_backward_reaches_decoder_and_fusion_not_target(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr").train()
        result = system(
            inputs(), torch.ones(6, 12, dtype=torch.bool),
            [str(i) for i in range(6)], "Ball", 0, 0, 0,
        )
        result["loss"].backward()
        self.assertTrue(any(
            value.grad is not None
            for value in system.recovery_heads.parameters()
        ))
        self.assertTrue(any(
            value.grad is not None
            for value in system.pamfn.stage1.parameters()
        ))
        self.assertTrue(all(
            value.grad is None
            for value in system.target_embeddings.parameters()
        ))

    def test_prediction_and_target_are_finite(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr").eval()
        with torch.no_grad():
            result = system(
                inputs(), torch.ones(6, 12, dtype=torch.bool),
                [str(i) for i in range(6)], "Ball", 0, 0, 0,
            )
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertTrue(torch.isfinite(result["prediction"]).all())

    def test_shuffle_changes_only_other_modalities(self):
        value = inputs(batch=4, steps=8)
        valid = torch.ones(4, 8, dtype=torch.bool)
        temporal = shuffle_other_modalities(
            value, valid, "V", "temporal", (0,)
        )
        cross = shuffle_other_modalities(
            value, valid, "V", "cross_video", (0,)
        )
        torch.testing.assert_close(temporal["V"], value["V"])
        torch.testing.assert_close(cross["V"], value["V"])
        self.assertFalse(torch.equal(temporal["F"], value["F"]))
        self.assertFalse(torch.equal(cross["A"], value["A"]))

    def test_export_removes_recovery_modules_and_restores_score_head(self):
        model = small_pamfn()
        original = copy.deepcopy(model.fc.state_dict())
        system = CMSRPretrainer(model, "cmsr")
        state = system.pamfn_state_for_supervised(original)
        self.assertFalse(any("recovery" in name for name in state))
        self.assertEqual(
            state_dict_sha256(system.pamfn.fc.state_dict()),
            state_dict_sha256(original),
        )

    def test_checkpoint_reload_is_exact(self):
        system = CMSRPretrainer(small_pamfn(), "cmsr")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.pt"
            torch.save({"state": system.state_dict()}, path)
            loaded = _load_checkpoint(path)["state"]
        self.assertEqual(
            state_dict_sha256(system.state_dict()),
            state_dict_sha256(loaded),
        )


if __name__ == "__main__":
    unittest.main()
