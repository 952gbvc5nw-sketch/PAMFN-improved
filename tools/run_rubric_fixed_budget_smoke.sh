#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
FORMAL_ROOT="${FORMAL_ROOT:-results/rubric_rg_seed0}"
ROOT="${ROOT:-results/rubric_fixed_budget_smoke}"
REPORT_ROOT="${REPORT_ROOT:-reports/rubric_fixed_budget_smoke}"

python tools/audit_original_rubric_budget.py \
  --output "$REPORT_ROOT/original_budget_audit.csv"

for method in base factor_aux; do
  destination="$ROOT/Ball/$method"
  mkdir -p "$destination"
  python -u main_fixed_budget.py \
    --gpu "$GPU" --action Ball --method "$method" --seed 0 \
    --formal_root "$FORMAL_ROOT" --output_dir "$destination" \
    --max_steps 2 2>&1 | tee "$destination/train.log"
done

python tools/check_fixed_budget_fairness.py \
  --root "$ROOT" --task Ball \
  --output "$REPORT_ROOT/ball_fairness.json"

echo FIXED_BUDGET_SMOKE_PASS
