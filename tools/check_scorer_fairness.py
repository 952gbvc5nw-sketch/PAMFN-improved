import argparse
import json
from pathlib import Path


MODES = ("original", "segment_mean", "weighted_segment", "fusion_state")
SHARED_TRACE_FIELDS = (
    "split_hash", "dataset_hash", "train_ids_hash", "validation_ids_hash",
    "test_ids_hash",
    "initial_pamfn_state_hash", "initial_score_head_hash",
    "initialization_seed", "modality_checkpoint_hashes",
    "data_loader_generator_seed", "crop_seed", "worker_seed_rule",
    "validation_gumbel_seed", "test_gumbel_seed",
    "optimizer_config_hash", "scheduler_config_hash", "training_epochs",
)


def compare(root, task):
    traces = {}
    metrics = {}
    for mode in MODES:
        directory = Path(root) / task / mode
        traces[mode] = json.loads(
            (directory / "fairness_trace.json").read_text(encoding="utf-8")
        )
        metrics[mode] = json.loads(
            (directory / "final_test_metrics.json").read_text(encoding="utf-8")
        )
    checks = {}
    for name in SHARED_TRACE_FIELDS:
        checks[name + "_match"] = len({
            json.dumps(traces[mode][name], sort_keys=True)
            for mode in MODES
        }) == 1
    epoch_traces = [traces[mode]["epochs"] for mode in MODES]
    for field in ("sample_order_hash", "crop_trace_hash"):
        checks[field + "_match"] = all(
            [row[field] for row in epoch_traces[0]]
            == [row[field] for row in candidate]
            for candidate in epoch_traces[1:]
        )
    for mode in MODES:
        checks[mode + "_test_once"] = metrics[mode]["test_evaluations"] == 1
        checks[mode + "_git_commit"] = traces[mode]["git_commit"] != "unavailable"
        if mode == "original":
            checks[mode + "_no_scorer_parameters"] = (
                int(traces[mode]["auxiliary_parameter_count"]) == 0
            )
        else:
            checks[mode + "_has_scorer_parameters"] = (
                int(traces[mode]["auxiliary_parameter_count"]) > 0
            )
            checks[mode + "_diagnostics_present"] = "scorer" in metrics[mode]
            checks[mode + "_scorer_updated"] = (
                traces[mode]["initial_temporal_scorer_state_hash"]
                != traces[mode]["selected_temporal_scorer_state_hash"]
            )
    return {"task": task, "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare(args.root, args.task)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        failed = [name for name, value in result["checks"].items() if not value]
        raise AssertionError("SCORER_FAIRNESS_FAIL: " + ", ".join(failed))
    print("SCORER_FAIRNESS_PASS: " + args.task)


if __name__ == "__main__":
    main()
