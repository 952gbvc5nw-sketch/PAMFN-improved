import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pipeline_clean import load_checkpoint, save_checkpoint
from pipeline_vsft import (
    VSFTPhaseGuard,
    _build_initialized_model,
    _full_train_ids,
    _phase_checkpoint_payload,
    _train_limited_epoch,
    go_vsft,
    optimizer_step_budget,
)
from utils.reproducibility import state_dict_sha256


class ToyDataset(Dataset):
    def __init__(self, count=10):
        self.values = torch.linspace(0.0, 1.0, count).unsqueeze(1)
        self.labels = [("sample_{}".format(i), float(self.values[i]))
                       for i in range(count)]
        self.epoch = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample_id, label = self.labels[index]
        value = self.values[index]
        return value, value, value, torch.tensor(label), sample_id

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def crop_trace_entry(self, sample_id):
        return self.epoch, sample_id, 0


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)

    def forward(self, inputs):
        return self.fc(inputs["V"]).reshape(-1), {}

    @staticmethod
    def call_loss(prediction, label):
        return torch.mean((prediction.reshape(-1) - label.reshape(-1)) ** 2)


class VSFTProtocolTests(unittest.TestCase):
    def test_optimizer_budget_uses_full_train_steps(self):
        budget, steps_per_epoch = optimizer_step_budget(100, 200, 32)
        self.assertEqual(steps_per_epoch, 7)
        self.assertEqual(budget, 700)
        fisv_budget, fisv_steps = optimizer_step_budget(100, 400, 32)
        self.assertEqual((fisv_budget, fisv_steps), (1300, 13))

    def test_phase_guard_blocks_early_and_repeated_test(self):
        guard = VSFTPhaseGuard()
        guard.require_validation()
        with self.assertRaisesRegex(RuntimeError, "before full-train"):
            guard.require_test()
        guard.start_fulltrain()
        with self.assertRaisesRegex(RuntimeError, "forbidden"):
            guard.require_validation()
        guard.start_test()
        guard.require_test()
        with self.assertRaisesRegex(RuntimeError, "only be evaluated once"):
            guard.require_test()

    def test_full_train_reconstructs_official_ids(self):
        split = {
            "task": "Synthetic",
            "train_ids": ["a", "c"],
            "validation_ids": ["b"],
            "test_ids": ["z"],
        }
        with mock.patch(
                "pipeline_vsft.read_labels",
                return_value=[("a", 0.1), ("b", 0.2), ("c", 0.3)]):
            self.assertEqual(_full_train_ids(split), ["a", "b", "c"])

    def test_full_train_rejects_test_overlap(self):
        split = {
            "task": "Synthetic",
            "train_ids": ["a"],
            "validation_ids": ["b"],
            "test_ids": ["b"],
        }
        with mock.patch(
                "pipeline_vsft.read_labels",
                return_value=[("a", 0.1), ("b", 0.2)]):
            with self.assertRaisesRegex(ValueError, "overlap"):
                _full_train_ids(split)

    def test_partial_epoch_stops_at_exact_optimizer_steps(self):
        model = ToyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = DataLoader(ToyDataset(10), batch_size=2, shuffle=False)
        result = _train_limited_epoch(
            model, optimizer, None, loader, epoch=0, remaining_steps=3
        )
        self.assertEqual(result["optimizer_steps"], 3)

    def test_phase_b_reinitialization_recovers_canonical_state(self):
        model_config = {"model_name": "toy", "model_conf": {}}
        optimizer_config = {
            "optim": "Adam", "lr": 1e-3, "reduce_fc_lr": False,
        }
        scheduler_config = {
            "scheduler": "none", "epoch_num": 2,
            "scheduler_steps": {},
        }
        with mock.patch(
                "pipeline_vsft.build_model", side_effect=lambda **_: ToyModel()):
            first = _build_initialized_model(
                "Synthetic", 0, model_config,
                optimizer_config, scheduler_config,
            )
            initial_hash = first[4]
            loader = DataLoader(ToyDataset(4), batch_size=2, shuffle=False)
            _train_limited_epoch(
                first[0], first[1], first[2], loader, 0, 1
            )
            trained_hash = state_dict_sha256(first[0].state_dict())
            second = _build_initialized_model(
                "Synthetic", 0, model_config,
                optimizer_config, scheduler_config,
            )
        self.assertEqual(second[4], initial_hash)
        self.assertNotEqual(trained_hash, second[6])

    def test_fulltrain_checkpoint_reload_is_elementwise_identical(self):
        model = ToyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        split = {
            "task": "Synthetic", "train_ids": ["a"],
            "validation_ids": ["b"], "test_ids": ["c"],
            "thresholds": [0.25, 0.5, 0.75],
        }
        payload = _phase_checkpoint_payload(
            model, optimizer, None, "Synthetic", 0, 0,
            "fulltrain", 3, 0, split, {},
            extra={"selected_optimizer_steps": 3},
        )
        expected = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as directory:
            path = directory + "/fulltrain_final.pt"
            save_checkpoint(path, payload)
            restored = ToyModel()
            loaded = load_checkpoint(
                path, restored, expected_task="Synthetic", expected_seed=0
            )
        self.assertEqual(loaded["phase"], "fulltrain")
        self.assertEqual(loaded["optimizer_steps"], 3)
        for name, value in restored.state_dict().items():
            torch.testing.assert_allclose(value, expected[name], rtol=0, atol=0)

    def test_cpu_synthetic_vsft_end_to_end(self):
        dev_loader = DataLoader(ToyDataset(8), batch_size=2, shuffle=False)
        validation_loader = DataLoader(
            ToyDataset(4), batch_size=1, shuffle=False
        )
        full_loader = DataLoader(ToyDataset(10), batch_size=2, shuffle=False)
        test_loader = DataLoader(ToyDataset(4), batch_size=1, shuffle=False)
        model_config = {"model_name": "toy", "model_conf": {}}
        optimizer_config = {
            "optim": "Adam", "lr": 1e-3, "reduce_fc_lr": False,
        }
        scheduler_config = {
            "scheduler": "none", "epoch_num": 2,
            "scheduler_steps": {},
        }
        split = {
            "task": "Synthetic",
            "train_ids": ["sample_{}".format(i) for i in range(8)],
            "validation_ids": ["sample_8", "sample_9"],
            "test_ids": ["test_{}".format(i) for i in range(4)],
            "thresholds": [0.25, 0.5, 0.75],
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch(
                "pipeline_clean.build_clean_train_validation_loaders",
                return_value=(dev_loader, validation_loader, 11, 12)), mock.patch(
                "pipeline_vsft._full_train_ids",
                return_value=["sample_{}".format(i) for i in range(10)]), mock.patch(
                "pipeline_vsft.build_full_train_loader",
                return_value=(
                    full_loader,
                    ["sample_{}".format(i) for i in range(10)], 13, 14,
                )), mock.patch(
                "pipeline_vsft.build_clean_test_loader",
                return_value=test_loader), mock.patch(
                "pipeline_vsft.build_model",
                side_effect=lambda **_: ToyModel()), mock.patch(
                "pipeline_vsft._modality_checkpoint_hashes",
                return_value={}):
            result = go_vsft(
                development_model_config=model_config,
                fulltrain_model_config=model_config,
                optimizer_config=optimizer_config,
                scheduler_config=scheduler_config,
                dataset_config={"batch_size": 2, "num_workers": 0},
                original_epochs=2,
                split=split,
                output_dir=directory,
                seed=0,
                method="base",
                log_func=lambda _: None,
            )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            result["fulltrain_optimizer_steps"],
            result["selected_optimizer_steps"],
        )
        self.assertEqual(
            result["final_test"]["test_evaluations"], 1
        )
        self.assertTrue(
            result["protocol_integrity"]["optimizer_step_budget_exact"]
        )


if __name__ == "__main__":
    unittest.main()
