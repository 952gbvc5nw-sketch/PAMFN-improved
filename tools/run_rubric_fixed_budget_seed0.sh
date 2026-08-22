#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
FORMAL_ROOT="${FORMAL_ROOT:-results/rubric_rg_seed0}"
ROOT="${ROOT:-results/rubric_fixed_budget_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/rubric_fixed_budget}"
TASKS=(Ball Clubs Hoop Ribbon)

source_dirty="$(
  git status --porcelain --untracked-files=all \
    | grep -Ev '^\?\? (results|reports|splits)/' || true
)"
if [[ -n "$source_dirty" ]]; then
  echo "FORMAL_FORBIDDEN_DIRTY_WORKTREE"
  echo "$source_dirty"
  echo "Commit all experiment-source changes before starting the formal diagnostic."
  exit 2
fi
git rev-parse HEAD >/dev/null

python tools/audit_original_rubric_budget.py \
  --output "$REPORT_ROOT/original_budget_audit.csv"
python tools/audit_mtl_aqa.py \
  --output reports/mtl_aqa_feasibility.md

for task in "${TASKS[@]}"; do
  for method in base factor_aux; do
    destination="$ROOT/$task/$method"
    if [[ -f "$destination/fixed_budget_result.json" ]]; then
      echo "SKIP complete: task=$task method=$method"
      continue
    fi
    mkdir -p "$destination"
    python -u main_fixed_budget.py \
      --gpu "$GPU" --action "$task" --method "$method" --seed 0 \
      --formal_root "$FORMAL_ROOT" --output_dir "$destination" \
      2>&1 | tee "$destination/train.log"
  done
  python tools/check_fixed_budget_fairness.py \
    --root "$ROOT" --task "$task" \
    --output "$ROOT/$task/fairness_base_aux.json"
done

python tools/summarize_rubric_fixed_budget.py \
  --input_root "$ROOT" --vsft_root "$FORMAL_ROOT" \
  --output_dir "$REPORT_ROOT" --bootstrap 5000 --seed 20260817
