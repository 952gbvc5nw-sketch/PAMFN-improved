#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-2}"
ROOT="${ROOT:-results/cmsr_isolated_smoke}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_isolated_rerun}"
AUDIT_ROOT="${AUDIT_ROOT:-reports/cmsr_transfer}"
TASK=Ball
SEED=0
STATIC_SCALE=0.5

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
git diff --quiet
git diff --cached --quiet

python tools/check_cmsr_normcap_runtime.py --output_dir "$REPORT_ROOT" \
  2>&1 | tee "$REPORT_ROOT/unit_tests.md"

pretrain_dir="$ROOT/pretrain/$TASK"
mkdir -p "$pretrain_dir"
python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed "$SEED" --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original --representation_pretrain cmsr \
  --cmsr_pretrain_epochs 1 --cmsr_output_dir "$pretrain_dir" \
  2>&1 | tee "$pretrain_dir/pretrain.log"
pretrain="$pretrain_dir/cmsr_pretrain_final.pt"
python tools/validate_cmsr_pretrain_manifest.py \
  --checkpoint "$pretrain" --task "$TASK" --seed "$SEED" \
  --feats 2 --pretrain_epochs 1

for method in base pretrain_only static_matched norm_cap; do
  destination="$ROOT/$method/$TASK"
  mkdir -p "$destination"
  args=()
  if [[ "$method" != "base" ]]; then
    args+=(--cmsr_fairness_reference \
      "$ROOT/base/$TASK/fairness_rng_schedule.pt")
  fi
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
    --seed "$SEED" --epochs 1 --eval_protocol legacy \
    --quality_aux_mode none --scorer_mode original \
    --representation_pretrain none \
    --cmsr_score_priority_operation stage_c \
    --cmsr_score_priority_mode "$method" \
    --cmsr_score_priority_steps 2 \
    --cmsr_score_priority_output_dir "$destination" \
    --cmsr_pretrain_checkpoint "$pretrain" \
    --cmsr_transfer_audit_ids "$AUDIT_ROOT/audit_ids_$TASK.json" \
    --cmsr_static_scale "$STATIC_SCALE" \
    --cmsr_lightweight_logging \
    "${args[@]}" 2>&1 | tee "$destination/smoke.log"
done

python - "$ROOT" "$REPORT_ROOT/isolated_smoke_gate.json" <<'PY'
import json, sys
from pathlib import Path
root, output = Path(sys.argv[1]), Path(sys.argv[2])
methods = ("base", "pretrain_only", "static_matched", "norm_cap")
rows = {
    method: json.load(open(
        root / method / "Ball" / "stage_c_result.json", encoding="utf-8"
    )) for method in methods
}
cap_trace = root / "norm_cap" / "Ball" / "cap_scale_trace.csv"
checks = {
    "train_order_same": len({v["supervised_train_order_hash"] for v in rows.values()}) == 1,
    "crop_trace_same": len({v["supervised_crop_trace_hash"] for v in rows.values()}) == 1,
    "score_rng_trace_same": len({v["supervised_score_rng_trace_hash"] for v in rows.values()}) == 1,
    "base_no_recovery": rows["base"]["recovery_forward_count"] == 0,
    "pretrain_no_recovery": rows["pretrain_only"]["recovery_forward_count"] == 0,
    "static_dynamic_mask_same": rows["static_matched"]["supervised_recovery_mask_trace_hash"] == rows["norm_cap"]["supervised_recovery_mask_trace_hash"],
    "reload_exact": all(v["checkpoint_reload_max_metric_difference"] <= 1e-6 and v["checkpoint_reload_state_max_abs_difference"] == 0 for v in rows.values()),
    "norm_cap_exact_trace": (
        cap_trace.exists()
        and rows["norm_cap"].get("cap_scale_trace_count", 0) > 0
        and bool(rows["norm_cap"].get("cap_scale_trace_hash"))
    ),
}
passed = all(checks.values())
payload = {
    "decision": "CMSR_ISOLATED_SMOKE_PASS" if passed else "CMSR_ISOLATED_SMOKE_FAIL",
    "checks": checks,
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(payload["decision"])
if not passed:
    raise SystemExit(1)
PY
