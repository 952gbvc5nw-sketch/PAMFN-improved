"""Deterministic helpers used only by the Clean evaluation protocol."""

import contextlib
import hashlib
import json
import os
import random

import numpy as np
import torch


def stable_seed(*parts):
    payload = "\x1f".join(str(value) for value in parts).encode("utf-8")
    return int.from_bytes(
        hashlib.sha256(payload).digest()[:4], "big"
    ) & 0x7fffffff


def canonical_hash(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(state_dict, include=None):
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        if include is not None and not include(name):
            continue
        value = state_dict[name]
        if not torch.is_tensor(value):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else []
        ),
    }


def restore_rng_state(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if torch.cuda.is_available() and states.get("cuda"):
        torch.cuda.set_rng_state_all(states["cuda"])


def rng_states_equal(first, second):
    if first["python"] != second["python"]:
        return False
    first_numpy = first["numpy"]
    second_numpy = second["numpy"]
    if (
            first_numpy[0] != second_numpy[0]
            or not np.array_equal(first_numpy[1], second_numpy[1])
            or first_numpy[2:] != second_numpy[2:]):
        return False
    if not torch.equal(first["torch"], second["torch"]):
        return False
    first_cuda = first.get("cuda", ())
    second_cuda = second.get("cuda", ())
    return (
        len(first_cuda) == len(second_cuda)
        and all(torch.equal(a, b) for a, b in zip(first_cuda, second_cuda))
    )


def rng_state_sha256(states):
    digest = hashlib.sha256()
    digest.update(repr(states["python"]).encode("utf-8"))
    numpy_state = states["numpy"]
    digest.update(str(numpy_state[0]).encode("ascii"))
    digest.update(numpy_state[1].tobytes())
    digest.update(repr(numpy_state[2:]).encode("utf-8"))
    for value in (states["torch"],) + tuple(states.get("cuda", ())):
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def isolated_rng(seed):
    states = rng_state()
    seed_all(seed)
    try:
        yield
    finally:
        restore_rng_state(states)


def enable_deterministic_training():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    enabled = False
    deterministic_fn = getattr(
        torch, "use_deterministic_algorithms", None
    )
    if deterministic_fn is not None:
        deterministic_fn(True)
        enabled = True
    return {
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms": enabled,
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG", ""
        ),
    }
