#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/vsft_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/vsft_seed0}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
METHODS=(base unordered ordered)

for task in "${TASKS[@]}"; do
  for method in "${METHODS[@]}"; do
    case "$method" in
      base) aux="none" ;;
      unordered) aux="unordered_prototype" ;;
      ordered) aux="ordered_prototype" ;;
    esac
    destination="$ROOT/$task/$method"
    if [[ -f "$destination/vsft_result.json" ]]; then
      echo "SKIP complete: task=$task method=$method"
      continue
    fi
    mkdir -p "$destination"
    echo "START: task=$task method=$method gpu=$GPU"
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol fulltrain_val_selected \
      --split_seed 0 --val_ratio 0.2 \
      --quality_aux_mode "$aux" \
      --vsft_output_dir "$destination" \
      2>&1 | tee "$destination/train.log"
  done
done

python tools/summarize_vsft_seed0.py \
  --input_root "$ROOT" --output_dir "$REPORT_ROOT"
