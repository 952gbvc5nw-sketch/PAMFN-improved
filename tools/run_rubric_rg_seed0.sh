#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/rubric_rg_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/rubric/formal_seed0}"
TASKS=(Ball Clubs Hoop Ribbon)

python tools/audit_rubric_labels.py --output_dir reports/rubric
grep -q '"decision": "RUBRIC_DATA_PASS"' reports/rubric/data_manifest.json
git rev-parse HEAD >/dev/null

run_one() {
  local task="$1"
  local method="$2"
  local rubric_mode="$method"
  if [[ "$method" == "base" ]]; then rubric_mode="none"; fi
  local destination="$ROOT/$task/$method"
  if [[ -f "$destination/vsft_result.json" ]]; then
    echo "SKIP complete: task=$task method=$method"
    return
  fi
  mkdir -p "$destination"
  echo "START: task=$task method=$method gpu=$GPU"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
    --seed 0 --eval_protocol fulltrain_val_selected \
    --split_seed 0 --val_ratio 0.2 \
    --quality_aux_mode none --rubric_mode "$rubric_mode" \
    --vsft_require_git_commit \
    --vsft_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
}

for task in "${TASKS[@]}"; do
  run_one "$task" base
  run_one "$task" factor_aux
  python tools/check_rubric_fairness.py \
    --root "$ROOT" --task "$task" --methods base factor_aux \
    --output "$ROOT/$task/fairness_base_aux.json"
done

if ! python tools/summarize_rubric_seed0.py \
  --input_root "$ROOT" --output_dir "$REPORT_ROOT" \
  --stage factor_aux; then
  echo "FactorAux gate failed; FactorRule is intentionally not trained."
  exit 0
fi

for task in "${TASKS[@]}"; do
  run_one "$task" factor_rule
  python tools/check_rubric_fairness.py \
    --root "$ROOT" --task "$task" \
    --output "$ROOT/$task/fairness_all.json"
done

python tools/summarize_rubric_seed0.py \
  --input_root "$ROOT" --output_dir "$REPORT_ROOT" --stage final
