#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/reference_delta_smoke_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/reference_delta}"
MODES=(
  absolute global_delta progressive_mixed_delta
  progressive_multimodal_delta
)

mkdir -p "$ROOT/Ball" "$REPORT_ROOT"
for mode in "${MODES[@]}"; do
  destination="$ROOT/Ball/$mode"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action Ball --multi_modality \
    --seed 0 --eval_protocol legacy --epochs 1 \
    --quality_aux_mode none --scorer_mode original \
    --score_mode "$mode" --reference_smoke_steps 2 \
    --reference_delta_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
done

python tools/check_reference_delta_fairness.py \
  --root "$ROOT" --task Ball \
  --output "$ROOT/Ball/fairness_all_modes.json"

python tools/summarize_reference_delta_smoke.py \
  --root "$ROOT" \
  --fairness "$ROOT/Ball/fairness_all_modes.json" \
  --output "$REPORT_ROOT/smoke_test.md"

