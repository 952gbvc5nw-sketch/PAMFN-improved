#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-5}"
OUT="${OUT:-results/coral_legacy_seed0}"
ACTIONS=(TES PCS Ball Clubs Hoop Ribbon)

for task in "${ACTIONS[@]}"; do
  destination="$OUT/$task"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$task" \
    --multi_modality --seed 0 \
    --eval_protocol legacy --quality_aux_mode coral \
    --save_final_model "$destination/${task}_coral_seed0.pth" \
    2>&1 | tee "$destination/${task}_coral_seed0.log"
done

echo "Legacy CORAL seed-0 complete; report separately from Clean."
