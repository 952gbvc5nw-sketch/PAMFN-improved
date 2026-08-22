import argparse
import json
from pathlib import Path


SHARED_FIELDS = (
    "official_full_train_ids_hash",
    "fulltrain_sample_order_hash",
    "fulltrain_crop_trace_hash",
    "sampler_seed",
    "crop_seed",
    "initialization_seed",
    "initial_pamfn_state_hash",
    "initial_score_head_hash",
    "modality_checkpoint_hashes",
    "optimizer_config_hash",
    "scheduler_config_hash",
)


def compare(root, task):
    traces = {}
    integrity = {}
    for method in ("base", "factor_aux"):
        directory = Path(root) / task / method
        traces[method] = json.loads(
            (directory / "fairness_trace.json").read_text(encoding="utf-8")
        )
        integrity[method] = json.loads(
            (directory / "protocol_integrity.json").read_text(
                encoding="utf-8"
            )
        )
    checks = {
        name + "_match": traces["base"][name] == traces["factor_aux"][name]
        for name in SHARED_FIELDS
    }
    for method in ("base", "factor_aux"):
        value = integrity[method]
        checks.update({
            method + "_no_validation": value["validation_evaluations"] == 0,
            method + "_no_train_test": (
                value["test_evaluations_during_training"] == 0
            ),
            method + "_test_once": (
                value["test_evaluations_after_reload"] == 1
            ),
            method + "_exact_steps": value["optimizer_step_budget_exact"],
            method + "_reload_exact": value["checkpoint_reload_exact"],
            method + "_formal_config": value["formal_config_hash_match"],
        })
    return {"task": task, "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare(args.root, args.task)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        failed = [name for name, value in result["checks"].items() if not value]
        raise AssertionError("FIXED_BUDGET_FAIRNESS_FAIL: " + ", ".join(failed))
    print("FIXED_BUDGET_FAIRNESS_PASS: " + args.task)


if __name__ == "__main__":
    main()
