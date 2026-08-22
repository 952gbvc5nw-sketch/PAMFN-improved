import argparse
import csv
import json
from pathlib import Path


TASKS = ("TES", "PCS", "Ball", "Clubs", "Hoop", "Ribbon")
MODALITIES = ("V", "F", "A")


def _mean(values):
    return sum(values) / len(values)


def _relative_improvement(reference, candidate):
    return (reference - candidate) / reference


def _relative_increase(reference, candidate):
    return (candidate - reference) / reference


def _write_csv(path, rows):
    rows = list(rows)
    fields = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compute_gate(metrics_by_task):
    def condition(method, condition):
        return [
            metrics_by_task[task][method][condition]
            for task in TASKS
        ]

    temporal = condition("temporal_recovery", "aligned")
    aligned = condition("cmsr", "aligned")
    temporal_shuffle = condition("cmsr", "temporal_shuffle")
    cross_video_shuffle = condition("cmsr", "cross_video_shuffle")

    macro = {
        "temporal_aligned_loss": _mean([
            row["overall_loss"] for row in temporal
        ]),
        "cmsr_aligned_loss": _mean([
            row["overall_loss"] for row in aligned
        ]),
        "cmsr_temporal_shuffle_loss": _mean([
            row["overall_loss"] for row in temporal_shuffle
        ]),
        "cmsr_cross_video_shuffle_loss": _mean([
            row["overall_loss"] for row in cross_video_shuffle
        ]),
    }
    macro["cmsr_vs_temporal_relative_improvement"] = _relative_improvement(
        macro["temporal_aligned_loss"], macro["cmsr_aligned_loss"]
    )
    macro["temporal_shuffle_relative_increase"] = _relative_increase(
        macro["cmsr_aligned_loss"],
        macro["cmsr_temporal_shuffle_loss"],
    )
    macro["cross_video_shuffle_relative_increase"] = _relative_increase(
        macro["cmsr_aligned_loss"],
        macro["cmsr_cross_video_shuffle_loss"],
    )

    modality = {}
    for name in MODALITIES:
        values = {
            "temporal_aligned_loss": _mean([
                row["modalities"][name]["loss"] for row in temporal
            ]),
            "cmsr_aligned_loss": _mean([
                row["modalities"][name]["loss"] for row in aligned
            ]),
            "cmsr_temporal_shuffle_loss": _mean([
                row["modalities"][name]["loss"]
                for row in temporal_shuffle
            ]),
            "cmsr_cross_video_shuffle_loss": _mean([
                row["modalities"][name]["loss"]
                for row in cross_video_shuffle
            ]),
            "cmsr_aligned_variance_ratio": _mean([
                row["modalities"][name]["variance_ratio"]
                for row in aligned
            ]),
        }
        values["cmsr_better_than_temporal"] = (
            values["cmsr_aligned_loss"] < values["temporal_aligned_loss"]
        )
        values["temporal_shuffle_increased"] = (
            values["cmsr_temporal_shuffle_loss"]
            > values["cmsr_aligned_loss"]
        )
        values["cross_video_shuffle_increased"] = (
            values["cmsr_cross_video_shuffle_loss"]
            > values["cmsr_aligned_loss"]
        )
        values["variance_ratio_pass"] = (
            values["cmsr_aligned_variance_ratio"] >= 0.10
        )
        modality[name] = values

    counts = {
        "cmsr_better_modalities": sum(
            row["cmsr_better_than_temporal"] for row in modality.values()
        ),
        "temporal_shuffle_increased_modalities": sum(
            row["temporal_shuffle_increased"] for row in modality.values()
        ),
        "cross_video_shuffle_increased_modalities": sum(
            row["cross_video_shuffle_increased"]
            for row in modality.values()
        ),
        "collapsed_modalities": sum(
            not row["variance_ratio_pass"] for row in modality.values()
        ),
    }
    checks = {
        "cmsr_vs_temporal_overall_5pct": (
            macro["cmsr_vs_temporal_relative_improvement"] >= 0.05
        ),
        "cmsr_vs_temporal_at_least_2_modalities": (
            counts["cmsr_better_modalities"] >= 2
        ),
        "temporal_shuffle_overall_3pct": (
            macro["temporal_shuffle_relative_increase"] >= 0.03
        ),
        "temporal_shuffle_at_least_2_modalities": (
            counts["temporal_shuffle_increased_modalities"] >= 2
        ),
        "cross_video_shuffle_overall_3pct": (
            macro["cross_video_shuffle_relative_increase"] >= 0.03
        ),
        "cross_video_shuffle_at_least_2_modalities": (
            counts["cross_video_shuffle_increased_modalities"] >= 2
        ),
        "no_recovery_collapse": counts["collapsed_modalities"] < 2,
    }
    passed = all(checks.values())
    return {
        "decision": (
            "CMSR_MECHANISM_PASS" if passed else "CMSR_MECHANISM_FAIL"
        ),
        "checks": checks,
        "macro": macro,
        "modality": modality,
        "counts": counts,
        "gate_thresholds": {
            "cmsr_vs_temporal_relative_improvement": 0.05,
            "shuffle_relative_increase": 0.03,
            "minimum_modalities": 2,
            "minimum_variance_ratio": 0.10,
            "collapse_if_modalities_below_ratio": 2,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    metrics = {}
    metric_rows = []
    comparison_rows = []
    history_rows = []
    for task in TASKS:
        path = root / task / "mechanism" / "mechanism_metrics.json"
        if not path.exists():
            raise FileNotFoundError("missing mechanism result: {}".format(path))
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("task") != task or value.get("seed") != 0:
            raise ValueError("CMSR_MECHANISM_TASK_SEED_MISMATCH: " + task)
        if value.get("audit_split") != "official_train_only":
            raise ValueError("CMSR mechanism audit used the wrong split")
        if value.get("audit_uses_labels") is not False:
            raise ValueError("CMSR mechanism audit must not use labels")
        metrics[task] = value

        for method, conditions in (
                ("temporal_recovery", value["temporal_recovery"]),
                ("cmsr", value["cmsr"])):
            for condition_name, condition in conditions.items():
                metric_rows.append({
                    "task": task,
                    "method": method,
                    "condition": condition_name,
                    "target": "overall",
                    "loss": condition["overall_loss"],
                    "prediction_variance": "",
                    "target_variance": "",
                    "variance_ratio": "",
                    "permutations": condition["permutations"],
                    "shuffle_changed_fraction":
                        condition["shuffle_changed_fraction"],
                })
                for modality in MODALITIES:
                    row = condition["modalities"][modality]
                    metric_rows.append({
                        "task": task,
                        "method": method,
                        "condition": condition_name,
                        "target": modality,
                        "loss": row["loss"],
                        "prediction_variance": row["prediction_variance"],
                        "target_variance": row["target_variance"],
                        "variance_ratio": row["variance_ratio"],
                        "permutations": condition["permutations"],
                        "shuffle_changed_fraction":
                            condition["shuffle_changed_fraction"],
                    })

        temporal = value["temporal_recovery"]["aligned"]
        aligned = value["cmsr"]["aligned"]
        temporal_shuffle = value["cmsr"]["temporal_shuffle"]
        cross_video = value["cmsr"]["cross_video_shuffle"]
        comparison_rows.append({
            "task": task,
            "temporal_aligned_loss": temporal["overall_loss"],
            "cmsr_aligned_loss": aligned["overall_loss"],
            "cmsr_vs_temporal_relative_improvement": _relative_improvement(
                temporal["overall_loss"], aligned["overall_loss"]
            ),
            "temporal_shuffle_loss": temporal_shuffle["overall_loss"],
            "temporal_shuffle_relative_increase": _relative_increase(
                aligned["overall_loss"], temporal_shuffle["overall_loss"]
            ),
            "cross_video_shuffle_loss": cross_video["overall_loss"],
            "cross_video_shuffle_relative_increase": _relative_increase(
                aligned["overall_loss"], cross_video["overall_loss"]
            ),
        })

        for method, directory in (
                ("temporal_masked_recovery", "temporal_pretrain"),
                ("cmsr", "cmsr_pretrain")):
            history_path = root / task / directory / "pretrain_loss_history.jsonl"
            lines = history_path.read_text(encoding="utf-8").splitlines()
            if len(lines) != 50:
                raise ValueError(
                    "CMSR formal pretraining did not complete 50 epochs: "
                    + str(history_path)
                )
            final = json.loads(lines[-1])
            if final.get("epoch") != 49:
                raise ValueError("CMSR final pretrain epoch is not 49")
            history_rows.append({"task": task, "method": method, **final})

    gate = compute_gate(metrics)
    _write_csv(output / "pretrain_modality_metrics.csv", metric_rows)
    _write_csv(output / "mechanism_aligned_vs_shuffle.csv", comparison_rows)
    _write_csv(output / "pretrain_final_epoch.csv", history_rows)
    (output / "mechanism_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )

    failed = [name for name, passed in gate["checks"].items() if not passed]
    lines = [
        "# CMSR mechanism decision", "",
        "Decision: `{}`".format(gate["decision"]), "",
        "This decision uses official training features only and no score labels.",
        "", "## Gate checks", "",
    ]
    lines.extend(
        "- {}: `{}`".format(name, passed)
        for name, passed in gate["checks"].items()
    )
    lines.extend(("", "## Failed checks", ""))
    lines.extend(
        ["- " + name for name in failed] if failed else ["- None"]
    )
    lines.extend(("", "## Next action", ""))
    lines.append(
        "Proceed to Legacy Stage A."
        if gate["decision"] == "CMSR_MECHANISM_PASS"
        else "Stop CMSR; do not run Legacy Stage A."
    )
    (output / "final_decision.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(gate["decision"])


if __name__ == "__main__":
    main()
