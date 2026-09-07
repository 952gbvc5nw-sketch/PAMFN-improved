#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
ROOT="${ROOT:-results/ordered_cmsr_factorial_smoke}"
REPORT_ROOT="${REPORT_ROOT:-reports/ordered_cmsr_factorial_smoke}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT" "$REPORT_ROOT/audit_ids"

python -m unittest tests.test_ordered_cmsr_factorial -v \
  2>&1 | tee "$REPORT_ROOT/unit_tests.log"
python tools/build_cmsr_historical_audit_ids.py \
  --output_dir "$REPORT_ROOT/audit_ids"
python -u tools/run_ordered_cmsr_factorial_task.py \
  --action Ball \
  --gpu "$GPU" \
  --seed 0 \
  --epochs 1 \
  --root "$ROOT" \
  --audit_ids "$REPORT_ROOT/audit_ids/audit_ids_Ball.json" \
  --smoke \
  --resume

test -f "$ROOT/seed0/Ball/factorial_result.json"
echo "ORDERED_CMSR_FACTORIAL_SMOKE_PASS"
