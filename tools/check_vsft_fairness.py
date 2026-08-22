import argparse
import json
from pathlib import Path


METHODS = ("base", "unordered", "ordered")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    traces = {}
    integrities = {}
    for method in METHODS:
        directory = root / args.task / method
        traces[method] = json.loads(
            (directory / "fairness_trace.json").read_text(encoding="utf-8")
        )
        integrities[method] = json.loads(
            (directory / "protocol_integrity.json").read_text(encoding="utf-8")
        )

    shared_fields = (
        "split_hash", "train_ids_hash", "validation_ids_hash",
        "test_ids_hash", "official_full_train_ids_hash",
        "initial_pamfn_state_hash", "initial_score_head_hash",
        "development_sampler_seed", "development_crop_seed",
        "fulltrain_sampler_seed", "fulltrain_crop_seed",
        "development_sample_order_hash", "development_crop_trace_hash",
    )
    checks = {}
    for field in shared_fields:
        values = {traces[method][field] for method in METHODS}
        checks[field + "_match"] = len(values) == 1
    # Full-train traces can have different lengths because each method selects
    # its own validation budget. Equal selected budgets must still produce the
    # same deterministic trace.
    for left_index, left in enumerate(METHODS):
        for right in METHODS[left_index + 1:]:
            pair = left + "_vs_" + right
            same_budget = (
                integrities[left]["selected_optimizer_steps"]
                == integrities[right]["selected_optimizer_steps"]
            )
            checks[pair + "_fulltrain_trace_if_same_budget"] = (
                not same_budget
                or (
                    traces[left]["fulltrain_sample_order_hash"]
                    == traces[right]["fulltrain_sample_order_hash"]
                    and traces[left]["fulltrain_crop_trace_hash"]
                    == traces[right]["fulltrain_crop_trace_hash"]
                )
            )
    integrity_fields = (
        "initial_pamfn_hash_match", "initial_score_head_hash_match",
        "phase_b_uses_all_official_train_ids",
        "phase_a_validation_returned_to_phase_b",
        "official_test_excluded_from_training",
        "optimizer_step_budget_exact",
    )
    for method in METHODS:
        checks[method + "_phase_b_did_not_load_phase_a"] = not integrities[
            method
        ]["phase_b_loaded_phase_a_weights"]
        checks[method + "_test_once"] = (
            integrities[method]["test_evaluations"] == 1
        )
        for field in integrity_fields:
            checks[method + "_" + field] = bool(integrities[method][field])
    report = {
        "task": args.task,
        "passed": all(checks.values()),
        "checks": checks,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError("VSFT fairness checks failed: {}".format(failed))
    print("VSFT fairness PASS: {}".format(args.task))


if __name__ == "__main__":
    main()
