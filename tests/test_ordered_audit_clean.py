import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from datasets import (
    clean_split,
    get_train_quality_thresholds,
    read_labels,
)
from models.pamfn import BaseModel, PAMFN
from pipeline_clean import (
    EpochDeterministicSampler,
    TestAccessGuard,
    _write_json,
    _pamfn_parameter,
    _resume_history,
    checkpoint_payload,
    evaluate,
    load_checkpoint,
    save_checkpoint,
)
from utils.reproducibility import isolated_rng, stable_seed
from utils.reproducibility import state_dict_sha256
from tools.audit_ordered_results import fisher_mean, occupancy_collapsed


def _assert_close(actual, expected, rtol=1e-5, atol=1e-8):
    if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
        difference = (actual - expected).abs().max().item()
        raise AssertionError(
            f"tensors are not close; max difference={difference}"
        )


def _small_pamfn(**overrides):
    def load_branch(path):
        modality = "V" if "_rgb_" in path else (
            "F" if "_flow_" in path else "A"
        )
        return BaseModel(8, 4, 0.0, modality=modality)

    config = dict(
        model_dim=4, fc_drop=0.0, fc_r=1, feat_drop=0.0,
        K=2, ms_heads=1, cm_heads=1, ckpt_dir="unused",
        rgb_ckpt_name="rgb", flow_ckpt_name="flow",
        audio_ckpt_name="audio", dataset_name="Ball",
        ordinal_quality_thresholds=(0.25, 0.5, 0.75),
        ordinal_prototype_dim=8,
    )
    config.update(overrides)
    with mock.patch("models.pamfn._torch_load", side_effect=load_branch):
        return PAMFN(**config)


class _ToyDataset(Dataset):
    def __init__(self, count=6):
        generator = torch.Generator().manual_seed(7)
        self.value = torch.randn(count, 8, 8, generator=generator)
        self.label = torch.linspace(0.1, 0.9, count)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        value = self.value[index]
        return value, value, value, self.label[index], 0


class OrderedAuditCleanTests(unittest.TestCase):
    def test_resume_repairs_history_from_checkpoint_record(self):
        existing = {"epoch": 0, "validation": {"srcc": 0.1, "mse": 1.0}}
        recovered = {"epoch": 1, "validation": {"srcc": 0.2, "mse": 0.5}}
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "validation_history.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(existing) + "\n")
            records = _resume_history(path, {
                "epoch": 1, "history_record": recovered,
            })
            self.assertEqual(records, [existing, recovered])
            with open(path, "r", encoding="utf-8") as handle:
                persisted = [json.loads(line) for line in handle]
            self.assertEqual(persisted, records)

    def test_legacy_checkpoint_resumes_with_complete_history(self):
        records = [
            {"epoch": epoch, "validation": {"srcc": 0.1, "mse": 1.0}}
            for epoch in range(3)
        ]
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "validation_history.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            self.assertEqual(
                _resume_history(path, {"epoch": 2}), records
            )

    def test_checkpoint_restores_exact_next_training_update(self):
        random.seed(101); np.random.seed(101); torch.manual_seed(101)
        model = nn.Linear(3, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1, gamma=0.5
        )

        def update(target_model, target_optimizer, target_scheduler):
            value = torch.randn(5, 3)
            target = torch.randn(5, 1)
            target_optimizer.zero_grad()
            loss = torch.mean((target_model(value) - target) ** 2)
            loss.backward()
            target_optimizer.step()
            target_scheduler.step()

        update(model, optimizer, scheduler)
        split = {
            "task": "Synthetic", "train_ids": ["train"],
            "validation_ids": ["validation"], "test_ids": ["test"],
            "thresholds": [0.25, 0.5, 0.75],
        }
        payload = checkpoint_payload(
            model, optimizer, scheduler, 0, 7, 3, split, 0.5, {}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "last.pt")
            save_checkpoint(path, payload)
            update(model, optimizer, scheduler)
            expected = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

            restored = nn.Linear(3, 1)
            restored_optimizer = torch.optim.Adam(
                restored.parameters(), lr=1e-3
            )
            restored_scheduler = torch.optim.lr_scheduler.StepLR(
                restored_optimizer, step_size=1, gamma=0.5
            )
            load_checkpoint(
                path, restored, restored_optimizer,
                restored_scheduler, restore_rng=True,
                expected_task="Synthetic", expected_seed=7,
            )
            update(restored, restored_optimizer, restored_scheduler)

        for name, value in restored.state_dict().items():
            _assert_close(value, expected[name], rtol=0, atol=0)
        self.assertEqual(
            restored_scheduler.state_dict(), scheduler.state_dict()
        )

    def test_json_writer_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "fairness", "task", "trace.json")
            _write_json(path, {"status": "ok"})
            with open(path, "r", encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"status": "ok"})

    def test_legacy_default_state_and_output_are_unchanged(self):
        torch.manual_seed(11)
        first = _small_pamfn()
        torch.manual_seed(11)
        second = _small_pamfn(ordinal_coral_weight=0.0)
        self.assertEqual(tuple(first.state_dict()), tuple(second.state_dict()))
        self.assertFalse(hasattr(first, "quality_projector"))
        first.eval(); second.eval()
        value = {name: torch.randn(2, 8, 8) for name in ("V", "F", "A")}
        torch.manual_seed(19)
        first_prediction = first(value)[0]
        torch.manual_seed(19)
        second_prediction = second(value)[0]
        _assert_close(first_prediction, second_prediction)

    def test_zero_prototype_weight_recovers_base_objective(self):
        model = _small_pamfn(ordinal_prototype_weight=0.0)
        prediction = torch.tensor([[0.2], [0.8]])
        target = torch.tensor([0.1, 0.9])
        components = model.call_training_loss_components(prediction, target)
        self.assertEqual(set(components), {"score_mse", "objective"})
        _assert_close(
            components["objective"], model.call_loss(prediction, target)
        )

    def test_checkpoint_thresholds_match_recalculation(self):
        model = _small_pamfn(
            ordinal_prototype_weight=1e-4,
            ordinal_quality_thresholds=get_train_quality_thresholds("Ball", 4),
        )
        saved = model.state_dict()["ordinal_thresholds"].numpy()
        expected = np.asarray(get_train_quality_thresholds("Ball", 4))
        np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-7)

    def test_clean_split_is_disjoint_and_exact_size(self):
        for task, train_size, val_size in (
                ("PCS", 320, 80), ("Ball", 160, 40)):
            split = clean_split(task, 0.2, 0, 4)
            train = set(split["train_ids"])
            validation = set(split["validation_ids"])
            test = set(split["test_ids"])
            self.assertEqual((len(train), len(validation)), (train_size, val_size))
            self.assertFalse(train & validation)
            self.assertFalse(train & test)
            self.assertFalse(validation & test)

    def test_clean_split_reproducibility_and_seed_change(self):
        first = clean_split("Ball", 0.2, 3, 4)
        repeat = clean_split("Ball", 0.2, 3, 4)
        changed = clean_split("Ball", 0.2, 4, 4)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first["validation_ids"], changed["validation_ids"])

    def test_clean_thresholds_use_new_train_subset_only(self):
        split = clean_split("Ball", 0.2, 0, 4)
        label_by_id = dict(read_labels("Ball", True))
        values = [label_by_id[value] for value in split["train_ids"]]
        expected = np.quantile(values, (0.25, 0.5, 0.75))
        np.testing.assert_allclose(split["thresholds"], expected)

    def test_coral_output_targets_and_ordered_thresholds(self):
        model = _small_pamfn(ordinal_coral_weight=1e-4)
        embedding = torch.randn(4, 8)
        logits = model._coral_logits(embedding)
        self.assertEqual(tuple(logits.shape), (4, 3))
        target = torch.tensor([0.1, 0.3, 0.6, 0.9])
        expected = torch.tensor([
            [0., 0., 0.], [1., 0., 0.],
            [1., 1., 0.], [1., 1., 1.],
        ])
        grades = torch.bucketize(target, model.ordinal_thresholds)
        levels = torch.arange(1, 4).unsqueeze(0)
        actual = (grades.unsqueeze(1) >= levels).float()
        _assert_close(actual, expected)
        thresholds = model.coral_thresholds()
        self.assertTrue(torch.all(thresholds[1:] > thresholds[:-1]))
        components = model.call_training_loss_components(
            torch.linspace(0.2, 0.8, 4), target,
            coral_logits=logits,
        )
        self.assertEqual(components["coral_rank_violation"].item(), 0)

    def test_coral_disabled_does_not_change_ordered(self):
        model = _small_pamfn(ordinal_prototype_weight=1e-4)
        self.assertFalse(hasattr(model, "coral_score"))
        self.assertTrue(hasattr(model, "quality_prototypes"))

    def test_fisher_and_occupancy_helpers(self):
        values = np.asarray((0.5, 0.7, 0.9))
        expected = np.tanh(np.mean(np.arctanh(values)))
        self.assertAlmostEqual(fisher_mean(values), expected)
        self.assertTrue(occupancy_collapsed((91, 3, 3, 3)))
        self.assertFalse(occupancy_collapsed((90, 4, 3, 3)))

    def test_checkpoint_reload_prediction_is_identical(self):
        torch.manual_seed(13)
        model = _small_pamfn(ordinal_coral_weight=1e-4)
        model.eval()
        loader = DataLoader(_ToyDataset(), batch_size=2, shuffle=False)
        torch.manual_seed(31)
        before = evaluate(model, loader, include_coral=False)["predictions"]
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        payload = {
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pt")
            save_checkpoint(path, payload)
            restored = _small_pamfn(ordinal_coral_weight=1e-4)
            load_checkpoint(path, restored)
            restored.eval()
            torch.manual_seed(31)
            after = evaluate(
                restored, loader, include_coral=False
            )["predictions"]
        np.testing.assert_array_equal(before, after)

    def test_clean_training_source_never_mentions_test_loader(self):
        import inspect
        import pipeline_clean
        source = inspect.getsource(pipeline_clean.go_clean)
        loop_source, final_source = source.split(
            "# The test loader first comes into existence", 1
        )
        self.assertNotIn("build_clean_test_loader", loop_source)
        self.assertIn("build_clean_test_loader", final_source)

    def test_test_access_guard_rejects_early_access(self):
        guard = TestAccessGuard()
        with self.assertRaisesRegex(RuntimeError, "before training"):
            guard.require_training_complete()
        guard.mark_training_complete()
        guard.require_training_complete()

    def test_isolated_evaluation_rng_does_not_leak(self):
        random.seed(5); np.random.seed(5); torch.manual_seed(5)
        expected = (
            random.random(), float(np.random.rand()),
            float(torch.rand(1).item()),
        )
        random.seed(5); np.random.seed(5); torch.manual_seed(5)
        with isolated_rng(99):
            random.random(); np.random.rand(); torch.rand(9)
        actual = (
            random.random(), float(np.random.rand()),
            float(torch.rand(1).item()),
        )
        self.assertEqual(actual, expected)

    def test_stable_seed_is_method_independent_when_not_in_key(self):
        first = stable_seed("Ball", 0, 0, "train_loader")
        repeat = stable_seed("Ball", 0, 0, "train_loader")
        changed = stable_seed("Ball", 1, 0, "train_loader")
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, changed)

    def test_epoch_sampler_is_reproducible_and_epoch_specific(self):
        dataset = list(range(50))
        sampler = EpochDeterministicSampler(dataset, 123)
        sampler.set_epoch(0)
        first = list(sampler)
        sampler.set_epoch(0)
        repeat = list(sampler)
        sampler.set_epoch(1)
        changed = list(sampler)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, changed)
        self.assertEqual(sorted(first), dataset)

    def test_clean_crop_changes_by_epoch_but_is_reproducible(self):
        from datasets import AQADataset
        dataset = object.__new__(AQADataset)
        dataset.deterministic_crop_seed = 123
        dataset.epoch = 0
        first = dataset._crop_start("sample", 1000000)
        repeat = dataset._crop_start("sample", 1000000)
        dataset.epoch = 1
        changed = dataset._crop_start("sample", 1000000)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, changed)

    def test_auxiliary_head_does_not_change_common_pamfn_hash(self):
        torch.manual_seed(41)
        base = _small_pamfn()
        torch.manual_seed(41)
        coral = _small_pamfn(ordinal_coral_weight=1e-4)
        torch.manual_seed(41)
        ordered = _small_pamfn(ordinal_prototype_weight=1e-4)
        hashes = {
            state_dict_sha256(
                model.state_dict(), _pamfn_parameter
            )
            for model in (base, coral, ordered)
        }
        self.assertEqual(len(hashes), 1)

    def test_manifest_task_seed_mismatch_is_explicit(self):
        from tools.audit_ordered_results import _validate_log
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text(
                "Run: action=TES feats=2 seed=0 epochs=100\n",
                encoding="utf-8",
            )
            ok, reason = _validate_log(path, "PCS", 0)
            self.assertFalse(ok)
            self.assertIn("mismatch", reason)

    def test_checkpoint_task_seed_mismatch_raises(self):
        model = _small_pamfn()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        payload = {
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "task": "TES",
            "seed": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pt")
            save_checkpoint(path, payload)
            with self.assertRaisesRegex(ValueError, "task mismatch"):
                load_checkpoint(path, model, expected_task="PCS")
            with self.assertRaisesRegex(ValueError, "seed mismatch"):
                load_checkpoint(path, model, expected_seed=1)


if __name__ == "__main__":
    unittest.main()
