#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
TASK="${TASK:-Ball}"
EPOCHS="${EPOCHS:-2}"
ROOT="${ROOT:-results/vsft_smoke_seed0}"

for method in base unordered ordered; do
  case "$method" in
    base) aux="none" ;;
    unordered) aux="unordered_prototype" ;;
    ordered) aux="ordered_prototype" ;;
  esac
  destination="$ROOT/$TASK/$method"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
    --seed 0 --epochs "$EPOCHS" \
    --eval_protocol fulltrain_val_selected \
    --split_seed 0 --val_ratio 0.2 \
    --quality_aux_mode "$aux" \
    --vsft_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
done

python tools/check_vsft_fairness.py \
  --root "$ROOT" --task "$TASK" \
  --output "$ROOT/$TASK/fairness_check.json"
