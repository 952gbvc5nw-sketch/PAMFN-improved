import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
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


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    root = Path(args.root) / "Ball"
    if not root.exists():
        root = Path(args.root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    temporal_dir = root / "temporal_pretrain"
    cmsr_dir = root / "cmsr_pretrain"
    temporal = read_json(temporal_dir / "pretrain_trace.json")
    cmsr = read_json(cmsr_dir / "pretrain_trace.json")
    histories = {
        "temporal_masked_recovery": json.loads(
            (temporal_dir / "pretrain_loss_history.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()[0]
        ),
        "cmsr": json.loads(
            (cmsr_dir / "pretrain_loss_history.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()[0]
        ),
    }
    supervised = {
        mode: read_json(root / (directory + "_supervised") / "supervised_smoke.json")
        for mode, directory in (
            ("none", "base"),
            ("temporal_masked_recovery", "temporal"),
            ("cmsr", "cmsr"),
        )
    }
    checks = {
        "same_initial_pamfn": (
            temporal["pretrain_initial_pamfn_hash"]
            == cmsr["pretrain_initial_pamfn_hash"]
        ),
        "same_modality_checkpoints": (
            temporal["modality_checkpoint_hashes"]
            == cmsr["modality_checkpoint_hashes"]
        ),
        "same_mask_trace": temporal["mask_trace_hash"] == cmsr["mask_trace_hash"],
        "same_parameter_count": (
            temporal["system_parameter_count"] == cmsr["system_parameter_count"]
            and temporal["trainable_parameter_count"]
            == cmsr["trainable_parameter_count"]
        ),
        "pretrain_test_access_zero": (
            temporal["test_access_count"] == 0
            and cmsr["test_access_count"] == 0
        ),
        "same_score_head_initialization": len({
            value["initial_score_head_hash"] for value in supervised.values()
        }) == 1,
        "same_supervised_order": len({
            value["supervised_train_order_hash"] for value in supervised.values()
        }) == 1,
        "same_supervised_crop": len({
            value["supervised_crop_trace_hash"] for value in supervised.values()
        }) == 1,
        "two_supervised_steps": all(
            value["optimizer_steps"] == 2 for value in supervised.values()
        ),
        "recovery_modules_discarded": all(
            not value["recovery_modules_in_supervised_checkpoint"]
            for value in supervised.values()
        ),
        "supervised_checkpoint_reload": all(
            value["checkpoint_reload_max_difference"] == 0
            for value in supervised.values()
        ),
    }
    for mode, history in histories.items():
        prefix = "temporal" if mode.startswith("temporal") else "cmsr"
        checks[prefix + "_finite_nonzero_loss"] = (
            math.isfinite(history["recovery_loss"])
            and history["recovery_loss"] > 0
        )
        checks[prefix + "_loss_decreased"] = (
            history["late_modality_cycle_loss"]
            < history["early_modality_cycle_loss"]
        )
        checks[prefix + "_decoder_gradient"] = history["decoder_gradient_norm"] > 0
        checks[prefix + "_mixed_gradient"] = history["mixed_gradient_norm"] > 0
        checks[prefix + "_target_gradient_zero"] = history["target_gradient_norm"] == 0

    write_csv(output / "pretrain_loss_history.csv", [
        {"mode": mode, **history} for mode, history in histories.items()
    ])
    write_csv(output / "mask_audit.csv", [
        *read_csv(temporal_dir / "mask_audit.csv"),
        *read_csv(cmsr_dir / "mask_audit.csv"),
    ])
    write_csv(output / "trainable_parameter_audit.csv", [
        *read_csv(temporal_dir / "trainable_parameter_audit.csv"),
        *read_csv(cmsr_dir / "trainable_parameter_audit.csv"),
    ])
    passed = all(checks.values())
    lines = [
        "# CMSR Ball smoke test", "",
        "Status: `{}`".format(
            "CMSR_SMOKE_PASS" if passed else "CMSR_SMOKE_FAIL"
        ), "", "## Checks", "",
    ]
    lines.extend(
        "- {}: `{}`".format(name, value)
        for name, value in sorted(checks.items())
    )
    lines.extend(("", "## Pretrain diagnostics", "", "```json",
                  json.dumps(histories, indent=2), "```", "",
                  "## Supervised diagnostics", "", "```json",
                  json.dumps(supervised, indent=2), "```", ""))
    (output / "smoke_test.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("CMSR_SMOKE_PASS" if passed else "CMSR_SMOKE_FAIL")
    if not passed:
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError("CMSR_SMOKE_FAIL: " + ", ".join(failed))


if __name__ == "__main__":
    main()
