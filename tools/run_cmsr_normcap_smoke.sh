#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-2}"
SEED0_ROOT="${SEED0_ROOT:-results/cmsr_score_priority_stage_c_seed0}"
PRETRAIN_ROOT="${PRETRAIN_ROOT:-results/cmsr_mechanism_seed0}"
AUDIT_ROOT="${AUDIT_ROOT:-reports/cmsr_transfer}"
ROOT="${ROOT:-results/cmsr_normcap_smoke_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_normcap}"
TASKS=(Ball Clubs)
METHODS=(base pretrain_only static_matched norm_cap)

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
if python -c "import pytest" >/dev/null 2>&1; then
  {
    echo "# Norm-Capped CMSR unit tests"
    echo
    python -m pytest -q tests/test_cmsr_score_priority.py
  } 2>&1 | tee "$REPORT_ROOT/unit_tests.md"
else
  {
    echo "# Norm-Capped CMSR server runtime self-check"
    echo
    echo "pytest unavailable; running dependency-free assertions."
    python tools/check_cmsr_normcap_runtime.py
  } 2>&1 | tee "$REPORT_ROOT/unit_tests.md"
fi
python tools/derive_cmsr_static_scale.py \
  --seed0_root "$SEED0_ROOT" --output_dir "$REPORT_ROOT"
STATIC_SCALE="$(python -c "import json; print(json.load(open('$REPORT_ROOT/static_scale.json'))['static_scale'])")"

for task in "${TASKS[@]}"; do
  pretrain="$PRETRAIN_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  audit_ids="$AUDIT_ROOT/audit_ids_$task.json"
  [[ -f "$pretrain" ]] || { echo "MISSING_PRETRAIN: $pretrain"; exit 2; }
  [[ -f "$audit_ids" ]] || { echo "MISSING_AUDIT_IDS: $audit_ids"; exit 2; }
  for method in "${METHODS[@]}"; do
    destination="$ROOT/$method/$task"
    mkdir -p "$destination"
    args=()
    if [[ "$method" != "base" ]]; then
      args+=(--cmsr_fairness_reference \
        "$ROOT/base/$task/fairness_rng_schedule.pt")
    fi
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_score_priority_operation stage_c \
      --cmsr_score_priority_mode "$method" \
      --cmsr_score_priority_steps 2 \
      --cmsr_score_priority_output_dir "$destination" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_audit_ids "$audit_ids" \
      --cmsr_static_scale "$STATIC_SCALE" \
      --cmsr_lightweight_logging \
      "${args[@]}" 2>&1 | tee "$destination/smoke.log"
  done
done

python - "$ROOT" "$REPORT_ROOT/smoke_gate.json" <<'PY'
import json, sys
from pathlib import Path
root, output = Path(sys.argv[1]), Path(sys.argv[2])
tasks = ("Ball", "Clubs")
methods = ("base", "pretrain_only", "static_matched", "norm_cap")
checks = {}
for task in tasks:
    rows = {
        method: json.load(open(
            root / method / task / "stage_c_result.json", encoding="utf-8"
        )) for method in methods
    }
    checks[task] = {
        "order_same": len({v["supervised_train_order_hash"] for v in rows.values()}) == 1,
        "crop_same": len({v["supervised_crop_trace_hash"] for v in rows.values()}) == 1,
        "base_no_recovery": rows["base"]["recovery_forward_count"] == 0,
        "pretrain_no_recovery": rows["pretrain_only"]["recovery_forward_count"] == 0,
        "static_dynamic_mask_same": rows["static_matched"]["supervised_recovery_mask_trace_hash"] == rows["norm_cap"]["supervised_recovery_mask_trace_hash"],
        "reload_exact": all(v["checkpoint_reload_max_metric_difference"] <= 1e-6 and v["checkpoint_reload_state_max_abs_difference"] == 0 for v in rows.values()),
    }
passed = all(all(row.values()) for row in checks.values())
payload = {"decision": "NORMCAP_CMSR_SMOKE_PASS" if passed else "NORMCAP_CMSR_SMOKE_FAIL", "checks": checks}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(payload["decision"])
if not passed:
    raise SystemExit(1)
PY
