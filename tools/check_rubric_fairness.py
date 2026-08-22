import argparse
import json
from pathlib import Path


METHODS = ("base", "factor_aux", "factor_rule")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    traces = {}
    integrities = {}
    for method in args.methods:
        directory = root / args.task / method
        traces[method] = json.loads(
            (directory / "fairness_trace.json").read_text(encoding="utf-8")
        )
        integrities[method] = json.loads(
            (directory / "protocol_integrity.json").read_text(
                encoding="utf-8"
            )
        )
    shared = (
        "split_hash", "train_ids_hash", "validation_ids_hash",
        "test_ids_hash", "official_full_train_ids_hash",
        "initial_pamfn_state_hash", "initial_score_head_hash",
        "development_sampler_seed", "development_crop_seed",
        "fulltrain_sampler_seed", "fulltrain_crop_seed",
        "development_sample_order_hash", "development_crop_trace_hash",
        "optimizer_config_hash", "scheduler_config_hash",
        "modality_checkpoint_hashes",
    )
    checks = {}
    for field in shared:
        serialized = {
            json.dumps(traces[method][field], sort_keys=True)
            for method in args.methods
        }
        checks[field + "_match"] = len(serialized) == 1
    for method in args.methods:
        integrity = integrities[method]
        checks[method + "_phase_b_fresh"] = not integrity[
            "phase_b_loaded_phase_a_weights"
        ]
        checks[method + "_test_once"] = integrity["test_evaluations"] == 1
        for field in (
                "initial_pamfn_hash_match", "initial_score_head_hash_match",
                "phase_b_uses_all_official_train_ids",
                "phase_a_validation_returned_to_phase_b",
                "official_test_excluded_from_training",
                "optimizer_step_budget_exact"):
            checks[method + "_" + field] = bool(integrity[field])
    report = {
        "task": args.task,
        "methods": args.methods,
        "passed": all(checks.values()),
        "checks": checks,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise AssertionError(
            "rubric fairness failed: {}".format(
                [key for key, value in checks.items() if not value]
            )
        )
    print("Rubric fairness PASS: " + args.task)


if __name__ == "__main__":
    main()
