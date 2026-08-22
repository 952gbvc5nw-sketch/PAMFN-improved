#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/scorer_smoke_seed0}"
REPORT="${REPORT:-reports/scorer/smoke_test.md}"
MODES=(original segment_mean weighted_segment fusion_state)

for mode in "${MODES[@]}"; do
  destination="$ROOT/Ball/$mode"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action Ball --multi_modality \
    --seed 0 --epochs 1 --eval_protocol clean \
    --split_seed 0 --val_ratio 0.2 \
    --clean_selection collapse_guarded_srcc \
    --quality_aux_mode none --scorer_mode "$mode" \
    --scorer_smoke_steps 2 --clean_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
done

python tools/check_scorer_fairness.py \
  --root "$ROOT" --task Ball \
  --output "$ROOT/Ball/fairness_all_modes.json"
python tools/summarize_scorer_smoke.py \
  --root "$ROOT" --output "$REPORT"
