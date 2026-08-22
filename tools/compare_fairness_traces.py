#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path


REQUIRED_EQUAL = (
    "split_hash", "train_ids_hash", "validation_ids_hash",
    "test_ids_hash", "initial_pamfn_state_hash",
    "initial_score_head_hash", "modality_checkpoint_hashes",
    "initialization_seed",
    "data_loader_generator_seed", "crop_seed", "worker_seed_rule",
    "sampler_seed_rule",
    "validation_gumbel_seed", "test_gumbel_seed",
    "optimizer_config_hash", "scheduler_config_hash",
    "training_epochs",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--methods", nargs="+", required=True,
    )
    parser.add_argument("--root", default="fairness_traces")
    args = parser.parse_args()
    traces = {}
    for method in args.methods:
        path = Path(args.root) / args.task / (
            f"seed_{args.seed}"
        ) / f"{method}.json"
        if not path.exists():
            raise FileNotFoundError(str(path))
        traces[method] = json.loads(path.read_text(encoding="utf-8"))
    reference_name = args.methods[0]
    reference = traces[reference_name]
    errors = []
    for method in args.methods[1:]:
        trace = traces[method]
        for key in REQUIRED_EQUAL:
            if trace.get(key) != reference.get(key):
                errors.append(
                    f"{method}: {key} differs from {reference_name}"
                )
        if len(trace.get("epochs", [])) != len(reference.get("epochs", [])):
            errors.append(f"{method}: epoch trace count differs")
            continue
        for left, right in zip(reference["epochs"], trace["epochs"]):
            for key in ("sample_order_hash", "crop_trace_hash"):
                if left.get(key) != right.get(key):
                    errors.append(
                        f"{method}: epoch {left['epoch']} {key} differs"
                    )
    if errors:
        print("FAIRNESS CHECK FAILED", file=sys.stderr)
        for value in errors:
            print(f"- {value}", file=sys.stderr)
        raise SystemExit(1)
    print(
        "FAIRNESS CHECK PASSED: "
        + ",".join(args.methods)
        + f" task={args.task} seed={args.seed}"
    )


if __name__ == "__main__":
    main()
