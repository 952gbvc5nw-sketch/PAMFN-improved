import copy
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from datasets import AQADataset
from models.pamfn import (
    BaseModel,
    CMFusion,
    PAMFN,
)
from tools.diagnose_s3c_temporal_quality import (
    numerical_equivalence_metrics,
)


def make_dataset(lengths, is_train=True, metadata=True, segments=8):
    dataset = AQADataset.__new__(AQADataset)
    dataset.is_train = is_train
    dataset.squeeze_rgb_feat = "mean"
    dataset.squeeze_flow_feat = None
    dataset.return_temporal_metadata = metadata
    dataset.segments = segments
    dataset.labels = [("sample", 0.5)]
    dataset.datas = {
        "rgb": {"sample": np.zeros((lengths[0], 2, 4), np.float32)},
        "flow": {"sample": np.zeros((lengths[1], 4), np.float32)},
        "audio": {"sample": np.zeros((lengths[2], 4), np.float32)},
    }
    return dataset


def make_model(num_heads=1, kinds=3, **options):
    branches = [
        BaseModel(4, 8, 0.0, "V"),
        BaseModel(4, 8, 0.0, "F"),
        BaseModel(4, 8, 0.0, "A"),
    ]
    with mock.patch(
            "models.pamfn._torch_load", side_effect=branches):
        kwargs = dict(
            model_dim=8,
            fc_drop=0.0,
            fc_r=2,
            feat_drop=0.0,
            K=kinds,
            ms_heads=num_heads,
            cm_heads=num_heads,
            ckpt_dir="unused",
            rgb_ckpt_name="unused",
            flow_ckpt_name="unused",
            audio_ckpt_name="unused",
            dataset_name="Ball",
            ordinal_prototype_weight=1e-4,
            ordinal_quality_thresholds=(0.25, 0.5, 0.75),
            ordinal_num_grades=4,
            ordinal_prototype_dim=16,
            ordinal_prototype_temperature=0.1,
            ordinal_prototype_order_margin=0.1,
            ordinal_prototype_order_scale=0.1,
        )
        kwargs.update(options)
        return PAMFN(**kwargs)


def make_input(batch=2, steps=16):
    return {
        "V": torch.randn(batch, steps, 4),
        "F": torch.randn(batch, steps, 4),
        "A": torch.randn(batch, steps, 4),
    }


class DatasetMetadataTest(unittest.TestCase):
    def test_default_tuple_is_legacy_compatible(self):
        sample = make_dataset((8, 8, 8), metadata=False)[0]
        self.assertEqual(sample[4], 0)

    def test_crop_pad_and_test_metadata(self):
        np.random.seed(1)
        cropped = make_dataset((10, 10, 10), segments=8)[0][4]
        self.assertEqual(cropped["valid_length"], 8)
        self.assertEqual(cropped["input_length"], 8)
        padded = make_dataset((5, 5, 5), segments=8)[0][4]
        self.assertEqual(padded["valid_length"], 5)
        self.assertEqual(padded["input_length"], 8)
        tested = make_dataset(
            (11, 11, 11), is_train=False, segments=8
        )[0][4]
        self.assertEqual(tested["valid_length"], 11)
        self.assertEqual(tested["input_length"], 11)

    def test_modality_length_mismatch_is_explicit(self):
        with self.assertRaisesRegex(
                ValueError, "MODALITY_LENGTH_MISMATCH"):
            make_dataset((8, 7, 8))[0]

    def test_mask_propagation(self):
        mask = torch.arange(16).unsqueeze(0) < torch.tensor([[11]])
        stage2 = PAMFN._stage2_valid_mask(mask)
        expected = F.max_pool1d(
            F.max_pool1d(mask.float().unsqueeze(1), 2, 2), 2, 2
        ).squeeze(1).bool()
        self.assertTrue(torch.equal(stage2, expected))
        self.assertEqual(tuple(stage2.shape), (1, 4))


class Stage3DecompositionTest(unittest.TestCase):
    def test_ulp_aware_audit_keeps_strict_failure_visible(self):
        value = torch.full((2, 8, 32), 256.0)
        target = value.mean(dim=2) + 3.0517578125e-05
        metrics = numerical_equivalence_metrics(
            value, target, dim=2
        )
        self.assertFalse(metrics["strict_pass"])
        self.assertTrue(metrics["ulp_aware_pass"])
        self.assertTrue(metrics["normwise_pass"])
        self.assertGreater(metrics["max_absolute_error"], 1e-5)
        self.assertLessEqual(metrics["max_error_over_ulp"], 2.0)

    def test_ulp_aware_audit_rejects_material_error(self):
        value = torch.full((2, 8, 32), 256.0)
        target = value.mean(dim=2) + 1e-3
        metrics = numerical_equivalence_metrics(
            value, target, dim=2
        )
        self.assertFalse(metrics["strict_pass"])
        self.assertFalse(metrics["ulp_aware_pass"])
        self.assertFalse(metrics["normwise_pass"])

    def test_cmfusion_identity_train_eval_heads_and_kinds(self):
        for training in (False, True):
            for heads in (1, 2):
                for kinds in (2, 4):
                    module = CMFusion(
                        8, kinds, num_heads=heads, gap=True, dropout=0.1
                    )
                    module.train(training)
                    feats = [
                        torch.randn(2, 8, 5) for _ in range(3)
                    ]
                    combined = torch.randn(2, 8, 1)
                    single = torch.randn(2, 8, 1)
                    output, _, info = module(
                        feats,
                        combined,
                        single,
                        torch.tensor(10.0),
                        return_temporal_contribution=True,
                    )
                    error = (
                        info["cross_temporal"].mean(dim=2)
                        - output.squeeze(2)
                    ).abs().max().item()
                    self.assertLessEqual(error, 1e-5)
                    self.assertTrue(torch.isfinite(
                        info["raw_cross_reconstruction_max_error"]
                    ))
                    self.assertTrue(torch.isfinite(output).all())

    def test_candidate_and_attention_are_computed_once(self):
        module = CMFusion(8, 3, num_heads=2, gap=True)
        module.eval()
        ffn_calls = [0, 0, 0]
        hooks = []
        for index, ffn in enumerate(module.ffn):
            hooks.append(ffn.register_forward_hook(
                lambda _m, _i, _o, index=index:
                ffn_calls.__setitem__(index, ffn_calls[index] + 1)
            ))
        original = module.fusion_f.self_attention
        attention_calls = []

        def counted(*args, **kwargs):
            attention_calls.append(1)
            return original(*args, **kwargs)

        module.fusion_f.self_attention = counted
        module(
            [torch.randn(2, 8, 5) for _ in range(3)],
            torch.randn(2, 8, 1),
            torch.randn(2, 8, 1),
            torch.tensor(10.0),
            return_temporal_contribution=True,
        )
        for hook in hooks:
            hook.remove()
        self.assertEqual(ffn_calls, [1, 1, 1])
        self.assertEqual(len(attention_calls), 1)

    def test_full_source_and_projector_identity(self):
        for training in (False, True):
            model = make_model(num_heads=2, kinds=3)
            model.train(training)
            inputs = make_input()
            metadata = {
                "sample_id": ["a", "b"],
                "valid_length": torch.tensor([16, 11]),
                "input_length": torch.tensor([16, 16]),
            }
            _, info = model(
                inputs,
                temporal_metadata=metadata,
                return_temporal_quality_source=True,
            )
            self.assertEqual(
                tuple(info["stage3_temporal_source"].shape),
                (2, 4, 24),
            )
            self.assertEqual(
                tuple(info["stage3_global_source"].shape), (2, 24)
            )
            self.assertLessEqual(
                float(info[
                    "source_reconstruction_max_error"
                ].detach()), 1e-5
            )
            self.assertLessEqual(
                float(info[
                    "projector_reconstruction_max_error"
                ].detach()),
                1e-5,
            )
            self.assertTrue(
                torch.isfinite(info["local_quality_embedding"]).all()
            )

    def test_default_path_keys_state_and_rng_calls_are_unchanged(self):
        model = make_model().eval()
        inputs = make_input()
        state = copy.deepcopy(model.state_dict())
        clone = make_model().eval()
        clone.load_state_dict(state, strict=True)

        with mock.patch(
                "models.pamfn.F.gumbel_softmax",
                wraps=F.gumbel_softmax,
        ) as gumbel:
            torch.manual_seed(7)
            prediction_default, info_default = model(inputs)
            default_calls = gumbel.call_count
        with mock.patch(
                "models.pamfn.F.gumbel_softmax",
                wraps=F.gumbel_softmax,
        ) as gumbel:
            torch.manual_seed(7)
            prediction_explicit, info_explicit = clone(
                inputs, return_temporal_quality_source=False
            )
            explicit_calls = gumbel.call_count
        self.assertTrue(torch.equal(
            prediction_default, prediction_explicit
        ))
        self.assertEqual(default_calls, explicit_calls)
        self.assertNotIn("stage3_temporal_source", info_default)
        self.assertEqual(set(info_default), set(info_explicit))

    def test_source_path_does_not_add_gumbel_or_dropout_calls(self):
        model = make_model().eval()
        inputs = make_input()
        metadata = {
            "sample_id": ["a", "b"],
            "valid_length": torch.tensor([16, 12]),
            "input_length": torch.tensor([16, 16]),
        }

        def counts(return_source):
            dropout_calls = []
            hooks = [
                module.register_forward_hook(
                    lambda _m, _i, _o: dropout_calls.append(1)
                )
                for module in model.modules()
                if isinstance(module, torch.nn.Dropout)
            ]
            with mock.patch(
                    "models.pamfn.F.gumbel_softmax",
                    wraps=F.gumbel_softmax,
            ) as gumbel:
                torch.manual_seed(11)
                model(
                    inputs,
                    temporal_metadata=(metadata if return_source else None),
                    return_temporal_quality_source=return_source,
                )
                result = (gumbel.call_count, len(dropout_calls))
            for hook in hooks:
                hook.remove()
            return result

        self.assertEqual(counts(False), counts(True))

    def test_source_path_does_not_add_bn_updates(self):
        default_model = make_model().train()
        source_model = make_model().train()
        source_model.load_state_dict(
            copy.deepcopy(default_model.state_dict()), strict=True
        )
        inputs = make_input()
        metadata = {
            "sample_id": ["a", "b"],
            "valid_length": torch.tensor([16, 12]),
            "input_length": torch.tensor([16, 16]),
        }
        torch.manual_seed(19)
        default_prediction, _ = default_model(inputs)
        torch.manual_seed(19)
        source_prediction, _ = source_model(
            inputs,
            temporal_metadata=metadata,
            return_temporal_quality_source=True,
        )
        self.assertTrue(torch.equal(
            default_prediction, source_prediction
        ))
        default_buffers = dict(default_model.named_buffers())
        source_buffers = dict(source_model.named_buffers())
        for name in default_buffers:
            if "running_" in name or "num_batches_tracked" in name:
                self.assertTrue(torch.equal(
                    default_buffers[name], source_buffers[name]
                ), name)

    def test_ordered_loss_updates_axis_and_prototypes(self):
        model = make_model().train()
        inputs = make_input()
        metadata = {
            "sample_id": ["a", "b"],
            "valid_length": torch.tensor([16, 12]),
            "input_length": torch.tensor([16, 16]),
        }
        prediction, info = model(
            inputs,
            temporal_metadata=metadata,
            return_temporal_quality_source=True,
        )
        components = model.call_training_loss_components(
            prediction,
            torch.tensor([0.2, 0.8]),
            **info,
        )
        components["objective"].backward()
        self.assertIsNotNone(model.quality_axis.grad)
        self.assertIsNotNone(model.quality_prototypes.grad)


if __name__ == "__main__":
    unittest.main()
