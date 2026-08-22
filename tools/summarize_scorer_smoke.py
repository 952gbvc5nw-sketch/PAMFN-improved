import argparse
import json
import math
from pathlib import Path

from check_scorer_fairness import MODES, compare


def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    if isinstance(value, (float, int)):
        return math.isfinite(value)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/scorer_smoke_seed0")
    parser.add_argument("--output", default="reports/scorer/smoke_test.md")
    args = parser.parse_args()
    root = Path(args.root)
    fairness = compare(root, "Ball")
    checks = {"fairness": fairness["passed"]}
    rows = []
    for mode in MODES:
        directory = root / "Ball" / mode
        metrics = json.loads(
            (directory / "final_test_metrics.json").read_text(encoding="utf-8")
        )
        history = [json.loads(line) for line in (
            directory / "validation_history.jsonl"
        ).read_text(encoding="utf-8").splitlines() if line.strip()]
        checks[mode + "_exact_two_steps"] = (
            len(history) == 1 and history[0].get("optimizer_steps") == 2
        )
        checks[mode + "_finite"] = finite(metrics)
        checks[mode + "_test_once"] = metrics["test_evaluations"] == 1
        if mode != "original":
            checks[mode + "_beta_used"] = (
                metrics["scorer"]["mean"]["beta"] > 0.02
            )
            checks[mode + "_weights_normalized"] = all(
                abs(row["attention_weight_sum"] - 1.0) <= 1e-6
                and row["padded_weight_sum"] == 0.0
                for row in metrics["scorer"]["per_video"]
            )
            components = history[0].get("train_components", {})
            checks[mode + "_nonzero_scorer_gradient"] = (
                components.get("scorer_parameter_grad_norm", 0) > 0
            )
            checks[mode + "_nonzero_beta_gradient"] = (
                components.get("scorer_beta_grad_abs", 0) > 0
            )
        rows.append((
            mode, metrics["srcc"], metrics["mse"],
            metrics.get("scorer", {}).get("mean", {}).get("beta", "n/a"),
        ))
    passed = all(checks.values())
    lines = [
        "# FSTES Ball smoke test", "",
        "Decision: `{}`".format(
            "SCORER_SMOKE_PASS" if passed else "SCORER_SMOKE_FAIL"
        ), "",
        "| mode | test SRCC | test MSE | beta |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        "| {} | {:.6f} | {:.6f} | {} |".format(*row)
        for row in rows
    )
    lines.extend(["", "```json", json.dumps(checks, indent=2), "```", ""])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print("SCORER_SMOKE_PASS" if passed else "SCORER_SMOKE_FAIL")
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
