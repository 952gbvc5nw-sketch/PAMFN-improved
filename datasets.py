import json
import os
import os.path as osp
import hashlib

import numpy as np
import torch
from torch.utils.data import Dataset


def zero_padding_torch(data, target_length):
    original_length = data.shape[0]
    zero_data = torch.zeros(
        (target_length - original_length,) + data.shape[1:]
    )
    return torch.cat([data, zero_data], dim=0)


def get_default_segments(dataset):
    if dataset in ("Ball", "Clubs", "Hoop", "Ribbon"):
        return 70
    if dataset in ("TES", "PCS"):
        return 130
    raise ValueError(f"{dataset} is not supported")


def read_labels(dataset_name, is_train):
    labels = []
    if dataset_name in ("Ball", "Clubs", "Hoop", "Ribbon"):
        label_path = osp.join(
            "./data/RG/",
            "train.txt" if is_train else "test.txt",
        )
        with open(label_path, "r") as handle:
            for index, line in enumerate(handle.readlines()):
                if index == 0:
                    continue
                values = line.strip().split()
                if values[0].startswith(dataset_name):
                    labels.append((values[0], float(values[3]) / 25))
    elif dataset_name in ("TES", "PCS"):
        label_path = osp.join(
            "./data/FISV",
            "train.txt" if is_train else "test.txt",
        )
        with open(label_path, "r") as handle:
            for line in handle.readlines():
                values = line.strip().split()
                score_index = 1 if dataset_name == "TES" else 2
                labels.append(
                    (values[0], float(values[score_index]) / 45)
                )
    else:
        raise ValueError(f"{dataset_name} is not supported")
    return labels


RG_RUBRIC_FACTORS = ("difficulty", "execution", "penalty")


def read_rg_rubric_labels(is_train):
    """Read only rubric fields explicitly present in the RG label header."""
    path = osp.join(
        "./data/RG/", "train.txt" if is_train else "test.txt"
    )
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.readlines()
    header = lines[0].split()
    required = (
        "Video_Name", "Difficulty_Score", "Execution_Score",
        "Total_Score", "Penalty",
    )
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f"RG rubric columns are missing: {missing}")
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        raw = dict(zip(header, line.split()))
        rows.append((raw["Video_Name"], {
            "total": float(raw["Total_Score"]) / 25.0,
            "difficulty": float(raw["Difficulty_Score"]),
            "execution": float(raw["Execution_Score"]),
            "penalty": float(raw["Penalty"]),
            "factor_mask": (1.0, 1.0, 1.0),
        }))
    return rows


def rubric_normalization_stats(dataset_name, sample_ids=None):
    """Return train-only min/max stats for real RG rubric factors."""
    if dataset_name not in ("Ball", "Clubs", "Hoop", "Ribbon"):
        raise ValueError("rubric factors are currently available only for RG")
    rows = read_rg_rubric_labels(True)
    if sample_ids is not None:
        allowed = set(sample_ids)
        rows = [row for row in rows if row[0] in allowed]
        if len(rows) != len(allowed):
            raise ValueError("rubric normalization IDs do not match RG labels")
    rows = [row for row in rows if row[0].startswith(dataset_name + "_")]
    if not rows:
        raise ValueError("rubric normalization requires non-empty training rows")
    result = {}
    for factor in RG_RUBRIC_FACTORS:
        values = np.asarray([row[1][factor] for row in rows], dtype=np.float64)
        minimum = float(values.min())
        maximum = float(values.max())
        if maximum == minimum:
            raise ValueError(f"INVALID_FACTOR_RANGE: {factor}")
        result[factor] = {"min": minimum, "max": maximum}
    return result


def get_train_quality_thresholds(dataset_name, num_grades=4):
    if num_grades < 2:
        raise ValueError("num_grades must be at least 2")
    values = np.asarray(
        [label for _, label in read_labels(dataset_name, True)],
        dtype=np.float64,
    )
    quantiles = np.arange(1, num_grades, dtype=np.float64)
    quantiles /= num_grades
    return tuple(
        float(value)
        for value in np.quantile(values, quantiles)
    )


def quality_thresholds_from_rows(rows, num_grades=4):
    if num_grades < 2:
        raise ValueError("num_grades must be at least 2")
    values = np.asarray([label for _, label in rows], dtype=np.float64)
    quantiles = np.arange(1, num_grades, dtype=np.float64) / num_grades
    return tuple(float(value) for value in np.quantile(values, quantiles))


def quality_grade_centers_from_rows(rows, thresholds):
    """Return train-only median normalized score for each quality grade."""
    values = np.asarray([label for _, label in rows], dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if values.size == 0:
        raise ValueError("quality grade centers require non-empty rows")
    if (
            thresholds.ndim != 1
            or not np.isfinite(thresholds).all()
            or not np.all(thresholds[:-1] < thresholds[1:])):
        raise ValueError("quality thresholds must be finite and increasing")
    grades = np.digitize(values, thresholds)
    centers = []
    for grade in range(thresholds.size + 1):
        members = values[grades == grade]
        if members.size == 0:
            raise ValueError(
                f"quality grade {grade + 1} has no training samples"
            )
        centers.append(float(np.median(members)))
    if not np.all(np.diff(centers) > 0):
        raise ValueError("quality grade centers must be strictly increasing")
    return tuple(centers)


def clean_train_grade_centers(dataset_name, split):
    """Compute grade centers from the Clean train subset only."""
    label_by_id = dict(read_labels(dataset_name, True))
    rows = [(sample_id, label_by_id[sample_id])
            for sample_id in split["train_ids"]]
    return quality_grade_centers_from_rows(rows, split["thresholds"])


def clean_split(dataset_name, val_ratio=0.2, split_seed=0, num_grades=4):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between zero and one")
    rows = read_labels(dataset_name, True)
    full_thresholds = quality_thresholds_from_rows(rows, num_grades)
    labels = np.asarray([label for _, label in rows], dtype=np.float64)
    grades = np.digitize(labels, full_thresholds)
    rng = np.random.RandomState(split_seed)
    validation_count = int(round(len(rows) * val_ratio))
    desired = np.bincount(grades, minlength=num_grades) * val_ratio
    allocations = np.floor(desired).astype(int)
    remainder = validation_count - int(allocations.sum())
    order = np.argsort(-(desired - allocations), kind="stable")
    allocations[order[:remainder]] += 1
    validation_indices = []
    for grade in range(num_grades):
        indices = np.flatnonzero(grades == grade)
        rng.shuffle(indices)
        validation_indices.extend(indices[:allocations[grade]].tolist())
    validation_set = set(validation_indices)
    train_rows = [row for index, row in enumerate(rows) if index not in validation_set]
    validation_ids = [rows[index][0] for index in range(len(rows)) if index in validation_set]
    train_ids = [sample_id for sample_id, _ in train_rows]
    test_ids = [sample_id for sample_id, _ in read_labels(dataset_name, False)]
    checksum_rows = [
        f"train\t{sample_id}\t{label:.12g}"
        for sample_id, label in rows
    ] + [
        f"test\t{sample_id}\t{label:.12g}"
        for sample_id, label in read_labels(dataset_name, False)
    ]
    checksum_payload = "\n".join(checksum_rows).encode("utf-8")
    return {
        "task": dataset_name,
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "thresholds": list(
            quality_thresholds_from_rows(train_rows, num_grades)
        ),
        "split_seed": int(split_seed),
        "val_ratio": float(val_ratio),
        "dataset_checksum": hashlib.sha256(checksum_payload).hexdigest(),
    }


def load_or_create_clean_split(
        dataset_name, split_dir="splits", val_ratio=0.2,
        split_seed=0, num_grades=4):
    path = osp.join(
        split_dir, dataset_name, f"split_seed_{split_seed}.json"
    )
    expected = clean_split(
        dataset_name, val_ratio, split_seed, num_grades
    )
    if osp.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved != expected:
            raise ValueError(f"existing clean split does not match: {path}")
        return saved, path
    os.makedirs(osp.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(expected, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)
    return expected, path


class AQADataset(Dataset):
    """Official PAMFN train-crop/full-test dataset."""

    def __init__(
            self, dataset_name, feat_dir,
            rgb_feat, flow_feat, audio_feat,
            squeeze_rgb_feat=None, squeeze_flow_feat=None,
            is_train=True, segments=-1, sample_ids=None,
            label_split=None, deterministic_crop_seed=None,
            training_seed=None, split_seed=None,
            return_rubric_labels=False, return_valid_mask=False,
            return_crop_metadata=False,
            **kwargs):
        super().__init__()
        del kwargs
        self.is_train = is_train
        self.squeeze_rgb_feat = squeeze_rgb_feat
        self.squeeze_flow_feat = squeeze_flow_feat
        self.deterministic_crop_seed = deterministic_crop_seed
        self.training_seed = training_seed
        self.split_seed = split_seed
        self.epoch = 0
        self.return_rubric_labels = bool(return_rubric_labels)
        self.return_valid_mask = bool(return_valid_mask)
        self.return_crop_metadata = bool(return_crop_metadata)
        label_is_train = (
            is_train if label_split is None else label_split == "train"
        )
        self.labels = read_labels(dataset_name, label_is_train)
        self.rubric_labels = None
        if self.return_rubric_labels:
            if dataset_name not in ("Ball", "Clubs", "Hoop", "Ribbon"):
                raise ValueError(
                    "rubric labels are currently available only for RG"
                )
            self.rubric_labels = dict(
                read_rg_rubric_labels(label_is_train)
            )
        if sample_ids is not None:
            rows = dict(self.labels)
            missing = [value for value in sample_ids if value not in rows]
            if missing:
                raise ValueError(f"unknown sample IDs: {missing[:3]}")
            self.labels = [(value, rows[value]) for value in sample_ids]
        self.datas = self.read_data(
            dataset_name, feat_dir, rgb_feat, flow_feat, audio_feat
        )
        self.segments = (
            get_default_segments(dataset_name)
            if segments < 0 else segments
        )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _crop_start(self, sample_name, available):
        if self.deterministic_crop_seed is None:
            return int(np.random.randint(available))
        payload = "\x1f".join((
            str(self.deterministic_crop_seed), str(self.epoch),
            sample_name, "0",
        )).encode("utf-8")
        seed = int.from_bytes(
            hashlib.sha256(payload).digest()[:4], "big"
        )
        return int(np.random.RandomState(seed).randint(available))

    def crop_trace_entry(self, sample_name):
        length = len(self.datas["rgb"][sample_name])
        if length > self.segments:
            start = self._crop_start(
                sample_name, length - self.segments
            )
        elif length < self.segments:
            start = -1
        else:
            start = 0
        return self.epoch, sample_name, int(start)

    @staticmethod
    def read_data(
            dataset_name, feat_dir, rgb_feat, flow_feat, audio_feat):
        feature_dataset = (
            "FISV" if dataset_name in ("TES", "PCS")
            else dataset_name
        )
        rgb_data = np.load(
            osp.join(
                feat_dir, f"{feature_dataset}_rgb_{rgb_feat}.npy"
            ),
            allow_pickle=True,
        ).item()
        flow_data = np.load(
            osp.join(
                feat_dir, f"{feature_dataset}_flow_{flow_feat}.npy"
            ),
            allow_pickle=True,
        ).item()
        audio_data = np.load(
            osp.join(
                feat_dir, f"{feature_dataset}_audio_{audio_feat}.npy"
            ),
            allow_pickle=True,
        ).item()
        return {
            "rgb": rgb_data,
            "flow": flow_data,
            "audio": audio_data,
        }

    def squeeze_dim(self, rgb_data, flow_data, audio_data):
        if self.squeeze_rgb_feat == "mean" and rgb_data.ndim == 3:
            rgb_data = rgb_data.mean(dim=1)
        elif self.squeeze_rgb_feat == "cat" and rgb_data.ndim == 3:
            rgb_data = rgb_data.view(rgb_data.shape[0], -1)
        if self.squeeze_flow_feat == "mean" and flow_data.ndim == 3:
            flow_data = flow_data.mean(dim=1)
        elif self.squeeze_flow_feat == "cat" and flow_data.ndim == 3:
            flow_data = flow_data.view(flow_data.shape[0], -1)
        return rgb_data, flow_data, audio_data

    def __getitem__(self, index):
        sample_name, label = self.labels[index]
        rgb_data = torch.from_numpy(
            self.datas["rgb"][sample_name]
        ).float()
        flow_data = torch.from_numpy(
            self.datas["flow"][sample_name]
        ).float()
        audio_data = torch.from_numpy(
            self.datas["audio"][sample_name]
        ).float()
        rgb_data, flow_data, audio_data = self.squeeze_dim(
            rgb_data, flow_data, audio_data
        )

        original_length = len(rgb_data)
        start_index = 0
        if self.is_train:
            if len(rgb_data) > self.segments:
                start_index = self._crop_start(
                    sample_name, len(rgb_data) - self.segments
                )
                stop_index = start_index + self.segments
                rgb_data = rgb_data[start_index:stop_index]
                audio_data = audio_data[start_index:stop_index]
                flow_data = flow_data[start_index:stop_index]
            elif len(rgb_data) < self.segments:
                rgb_data = zero_padding_torch(
                    rgb_data, self.segments
                )
                audio_data = zero_padding_torch(
                    audio_data, self.segments
                )
                flow_data = zero_padding_torch(
                    flow_data, self.segments
                )
                start_index = -1
            else:
                start_index = 0
        if self.return_crop_metadata:
            metadata = {
                "sample_id": sample_name,
                "crop_start": int(start_index),
                "original_length": int(original_length),
            }
        else:
            metadata = (
                sample_name
                if (
                    self.deterministic_crop_seed is not None
                    or self.return_valid_mask
                ) else 0
            )
        result = (rgb_data, audio_data, flow_data, label, metadata)
        extras = ()
        if self.return_rubric_labels:
            rubric = self.rubric_labels[sample_name]
            extras += ({
                "total": torch.tensor(
                    rubric["total"], dtype=torch.float32
                ),
                "difficulty": torch.tensor(
                    rubric["difficulty"], dtype=torch.float32
                ),
                "execution": torch.tensor(
                    rubric["execution"], dtype=torch.float32
                ),
                "penalty": torch.tensor(
                    rubric["penalty"], dtype=torch.float32
                ),
                "factor_mask": torch.tensor(
                    rubric["factor_mask"], dtype=torch.float32
                ),
            },)
        if self.return_valid_mask:
            valid_length = (
                min(original_length, self.segments)
                if self.is_train else original_length
            )
            mask = torch.arange(len(rgb_data)) < int(valid_length)
            extras += ({"valid_mask": mask},)
        return result + extras

    def __len__(self):
        return len(self.labels)
