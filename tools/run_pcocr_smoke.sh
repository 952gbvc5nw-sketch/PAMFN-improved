#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
ROOT="${ROOT:-results/pcocr_smoke_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/pcocr}"

mkdir -p "$ROOT" "$REPORT_ROOT"

python tools/audit_ordinal_pair_coverage.py \
  --output_dir "$REPORT_ROOT" \
  --batch_size 32 \
  --seed 0

python -m unittest -v tests.test_pcocr \
  2>&1 | tee "$REPORT_ROOT/unit_tests.md"

python -u tools/smoke_pcocr.py \
  --gpu "$GPU" \
  --output_dir "$ROOT" \
  --report "$REPORT_ROOT/smoke_test.md" \
  2>&1 | tee "$ROOT/smoke.log"

echo "PCOCR_SMOKE_PIPELINE_FINISHED"
