"""Build immutable source/data/feature provenance for PC-OCR Stage A."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
SOURCE_FILES = (
    "datasets.py",
    "main.py",
    "pipeline.py",
    "models/pamfn.py",
    "models/ordinal_contrastive.py",
    "tools/audit_ordinal_pair_coverage.py",
    "tools/audit_pcocr_pair_coverage.py",
    "tools/analyze_pcocr_checkpoint.py",
    "tools/build_pcocr_provenance.py",
    "tools/run_pcocr_smoke.sh",
    "tools/smoke_pcocr.py",
    "tools/run_pcocr_stage_a_task.py",
    "tools/run_pcocr_stage_a_seed0.sh",
    "tools/summarize_pcocr_stage_a.py",
    "tests/test_pcocr.py",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*arguments):
    completed = subprocess.run(
        ["git", *arguments], cwd=str(ROOT), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    return completed.stdout.strip()


def try_resolve_commit(reference):
    """Resolve an optional ref without making absence a fatal condition."""
    if not reference:
        return None
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", f"{reference}^{{commit}}"],
        cwd=str(ROOT), text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    if completed.returncode:
        return None
    return completed.stdout.strip()


def resolve_stable_source(preferred_ref):
    """Find the server-local commit immediately before PC-OCR appeared."""
    for reference in (
            preferred_ref, "agent/update-improved-code",
            "origin/agent/update-improved-code"):
        commit = try_resolve_commit(reference)
        if commit:
            return reference, commit, "named_ref"

    # Reconstructed/uploaded repositories often do not carry the original
    # local branch names.  The first commit that touched the new PC-OCR core
    # file is unambiguous; its first parent is the stable pre-PC-OCR source.
    history = git(
        "log", "--reverse", "--format=%H", "--",
        "models/ordinal_contrastive.py",
    ).splitlines()
    if not history:
        raise RuntimeError(
            "PCOCR_STABLE_SOURCE_UNRESOLVED: no named stable ref and "
            "no history for models/ordinal_contrastive.py"
        )
    introduction = history[0]
    parent = try_resolve_commit(f"{introduction}^")
    if parent is None:
        raise RuntimeError(
            "PCOCR_STABLE_SOURCE_UNRESOLVED: the first PC-OCR commit "
            "has no parent"
        )
    return (
        "parent_of_first_pcocr_commit", parent,
        f"history_fallback:{introduction}",
    )


def relevant_dirty_lines():
    allowed = (
        "reports/", "results/", "splits/", "archives/",
        "reference_banks/", ".tmp_",
    )
    # Do not use git() here: its global .strip() removes the leading status
    # column from the first porcelain line (for example `` M reports/...``),
    # which shifts path parsing by one character and creates a false dirty
    # source failure.  Preserve porcelain output byte-for-byte instead.
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=str(ROOT), text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip())
    lines = completed.stdout.splitlines()
    dirty = []
    for line in lines:
        path = line[3:].replace("\\", "/")
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not path.startswith(allowed):
            dirty.append(line)
    return dirty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat_dir", default="./data/features")
    parser.add_argument("--output", default="reports/pcocr/provenance.json")
    parser.add_argument(
        "--stable_ref", default="agent/update-improved-code",
        help=(
            "server-local branch/ref used as the stable Ordered source; "
            "its commit is resolved dynamically instead of using a "
            "machine-specific hard-coded hash"
        ),
    )
    args = parser.parse_args()
    dirty = relevant_dirty_lines()
    if dirty:
        print("PCOCR_FORMAL_SOURCE_NOT_COMMITTED")
        print("\n".join(dirty))
        raise SystemExit(2)

    source_hashes = {}
    for relative in SOURCE_FILES:
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(path)
        source_hashes[relative] = sha256_file(path)

    feature_root = (ROOT / args.feat_dir).resolve()
    task_inputs = {}
    for task in TASKS:
        dataset = "FISV" if task in ("TES", "PCS") else task
        label_root = ROOT / "data" / (
            "FISV" if task in ("TES", "PCS") else "RG"
        )
        features = {
            "rgb": feature_root / f"{dataset}_rgb_UMT.npy",
            "flow": feature_root / f"{dataset}_flow_I3D.npy",
            "audio": feature_root / f"{dataset}_audio_MAST.npy",
        }
        labels = {
            "train": label_root / "train.txt",
            "test": label_root / "test.txt",
        }
        for path in list(features.values()) + list(labels.values()):
            if not path.exists():
                raise FileNotFoundError(path)
        task_inputs[task] = {
            "feature_sha256": {
                name: sha256_file(path) for name, path in features.items()
            },
            "dataset_sha256": {
                name: sha256_file(path) for name, path in labels.items()
            },
            "feature_paths": {
                name: str(path) for name, path in features.items()
            },
            "dataset_paths": {
                name: str(path) for name, path in labels.items()
            },
        }

    frozen_config = {
        "protocol": "legacy",
        "seed": 0,
        "feats": 2,
        "batch_size": 32,
        "prototype_weight": 1e-4,
        "num_grades": 4,
        "prototype_dim": 128,
        "temperature": 0.1,
        "order_margin": 0.1,
        "order_scale": 0.1,
        "modes": [
            "none", "npair", "fixed_ordinal_margin",
            "prototype_calibrated",
        ],
    }
    config_text = json.dumps(
        frozen_config, sort_keys=True, separators=(",", ":")
    )
    stable_ref, stable_commit, stable_resolution = (
        resolve_stable_source(args.stable_ref)
    )
    experiment_commit = git("rev-parse", "HEAD")
    provenance = {
        "stable_source_branch": stable_ref,
        "stable_source_commit": stable_commit,
        "stable_source_resolution": stable_resolution,
        "experiment_branch": git("branch", "--show-current"),
        "experiment_commit": experiment_commit,
        "working_tree_clean_for_source": True,
        "git_diff_stat_from_stable": git(
            "diff", "--stat", f"{stable_commit}..{experiment_commit}"
        ),
        "source_file_sha256": source_hashes,
        "frozen_config": frozen_config,
        "config_sha256": hashlib.sha256(
            config_text.encode("utf-8")
        ).hexdigest(),
        "task_inputs": task_inputs,
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print("PCOCR_PROVENANCE_PASS")
    print(output)


if __name__ == "__main__":
    main()
