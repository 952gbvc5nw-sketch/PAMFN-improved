#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
EPOCHS="${EPOCHS:-2}"
SPLIT_SEED="${SPLIT_SEED:-0}"
ROOT="${ROOT:-results/ordered_audit_clean_smoke}"

python tools/audit_ordered_results.py \
  --manifest manifests/ordered_multiseed.yaml \
  --output_dir reports/ordered_audit

for task in PCS Hoop Ball; do
  mkdir -p "${ROOT}/${task}/legacy_ordered"
  python -u main.py \
    --gpu "${GPU}" --feats 2 --action "${task}" \
    --multi_modality --seed 0 --epochs "${EPOCHS}" \
    --eval_protocol legacy \
    --quality_aux_mode ordered_prototype \
    --save_final_model "${ROOT}/${task}/legacy_ordered/best_coef.pth" \
    2>&1 | tee "${ROOT}/${task}/legacy_ordered/train.log"

  for mode in none coral ordered_prototype; do
    output="${ROOT}/${task}/clean_${mode}"
    mkdir -p "${output}"
    python -u main.py \
      --gpu "${GPU}" --feats 2 --action "${task}" \
      --multi_modality --seed 0 --epochs "${EPOCHS}" \
      --eval_protocol clean --val_ratio 0.2 \
      --split_seed "${SPLIT_SEED}" \
      --quality_aux_mode "${mode}" \
      --clean_output_dir "${output}" \
      2>&1 | tee "${output}/train.log"
  done
done

