#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
TASK="${TASK:-Ball}"
EPOCHS="${EPOCHS:-2}"
ROOT="${ROOT:-results/rubric_smoke_seed0}"

python tools/audit_rubric_labels.py --output_dir reports/rubric
grep -q '"decision": "RUBRIC_DATA_PASS"' reports/rubric/data_manifest.json

for method in base factor_aux factor_rule; do
  rubric_mode="$method"
  if [[ "$method" == "base" ]]; then rubric_mode="none"; fi
  destination="$ROOT/$TASK/$method"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
    --seed 0 --epochs "$EPOCHS" \
    --eval_protocol fulltrain_val_selected \
    --split_seed 0 --val_ratio 0.2 \
    --quality_aux_mode none --rubric_mode "$rubric_mode" \
    --vsft_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
done

python tools/check_rubric_fairness.py \
  --root "$ROOT" --task "$TASK" \
  --output "$ROOT/$TASK/fairness_check.json"
