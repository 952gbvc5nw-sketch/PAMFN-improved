import argparse
import json
from pathlib import Path


MODES = (
    "absolute", "global_delta", "progressive_mixed_delta",
    "progressive_multimodal_delta",
)
SHARED_FIELDS = (
    "task", "seed", "initial_pamfn_hash", "dataset_hash",
    "reference_bank_hash", "optimizer_hash", "scheduler_hash",
    "git_commit", "modality_checkpoint_hashes",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    traces = {
        mode: json.loads((
            Path(args.root) / args.task / mode / "fairness_trace.json"
        ).read_text(encoding="utf-8"))
        for mode in MODES
    }
    checks = {}
    for field in SHARED_FIELDS:
        checks[field + "_match"] = len({
            json.dumps(traces[mode][field], sort_keys=True)
            for mode in MODES
        }) == 1
    for field in (
            "sample_order_hash", "crop_trace_hash", "pair_trace_hash"):
        values = [
            [epoch[field] for epoch in traces[mode]["epochs"]]
            for mode in MODES
        ]
        checks[field + "_match"] = all(
            value == values[0] for value in values[1:]
        )
    checks["absolute_has_no_added_parameters"] = (
        traces["absolute"]["auxiliary_parameter_count"] == 0
    )
    for mode in MODES[1:]:
        checks[mode + "_has_added_parameters"] = (
            traces[mode]["auxiliary_parameter_count"] > 0
        )
    result = {
        "task": args.task,
        "passed": all(checks.values()),
        "checks": checks,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(
            "REFERENCE_DELTA_FAIRNESS_FAIL: " + ", ".join(failed)
        )
    print("REFERENCE_DELTA_FAIRNESS_PASS: " + args.task)


if __name__ == "__main__":
    main()
