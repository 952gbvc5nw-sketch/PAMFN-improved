import argparse
import json
import math
from pathlib import Path


MODES = (
    "absolute", "global_delta", "progressive_mixed_delta",
    "progressive_multimodal_delta",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--fairness", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    checks = {}
    details = {}
    fairness = json.loads(Path(args.fairness).read_text(encoding="utf-8"))
    checks["fairness"] = bool(fairness["passed"])
    for mode in MODES:
        directory = root / "Ball" / mode
        metrics = json.loads(
            (directory / "final_metrics.json").read_text(encoding="utf-8")
        )
        history = json.loads(
            (directory / "legacy_history.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()[0]
        )
        finite = all(math.isfinite(float(value)) for value in (
            metrics["best_coef"], metrics["best_avg_coef"],
            metrics["same_checkpoint"]["mse"], history["train"]["objective"],
        ))
        checks[mode + "_finite"] = finite
        checks[mode + "_two_steps"] = (
            history["train"]["optimizer_steps"] == 2
        )
        checks[mode + "_checkpoint_reload"] = (
            metrics["checkpoint_reload_max_difference"] == 0
        )
        if mode != "absolute":
            gradients = history["train"]["stage_gradient_norms"]
            checks[mode + "_nonzero_stage_gradients"] = (
                bool(gradients) and all(value > 0 for value in gradients)
            )
            checks[mode + "_pair_distribution"] = (
                history["train"]["pair_distribution"] is not None
            )
        details[mode] = {
            "best_coef": metrics["best_coef"],
            "mse": metrics["same_checkpoint"]["mse"],
            "stage_gradient_norms": history["train"]["stage_gradient_norms"],
        }
    passed = all(checks.values())
    lines = [
        "# PMRDS Ball smoke test", "",
        "Status: `{}`".format(
            "REFERENCE_DELTA_SMOKE_PASS" if passed
            else "REFERENCE_DELTA_SMOKE_FAIL"
        ), "", "## Checks", "",
    ]
    lines.extend(
        "- {}: `{}`".format(name, value)
        for name, value in sorted(checks.items())
    )
    lines.extend(("", "## Diagnostics", "", "```json",
                  json.dumps(details, indent=2), "```", ""))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    if not passed:
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(
            "REFERENCE_DELTA_SMOKE_FAIL: " + ", ".join(failed)
        )
    print("REFERENCE_DELTA_SMOKE_PASS")


if __name__ == "__main__":
    main()

