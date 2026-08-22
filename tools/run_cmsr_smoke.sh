#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/cmsr_smoke_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr}"
TASK="Ball"

mkdir -p "$ROOT/$TASK" "$REPORT_ROOT"
echo "CMSR smoke: GPU=$GPU task=$TASK root=$ROOT"

python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed 0 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original \
  --representation_pretrain temporal_masked_recovery \
  --cmsr_pretrain_epochs 1 \
  --cmsr_output_dir "$ROOT/$TASK/temporal_pretrain" \
  2>&1 | tee "$ROOT/$TASK/temporal_pretrain.log"

python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed 0 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original \
  --representation_pretrain cmsr \
  --cmsr_pretrain_epochs 1 \
  --cmsr_output_dir "$ROOT/$TASK/cmsr_pretrain" \
  2>&1 | tee "$ROOT/$TASK/cmsr_pretrain.log"

python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original --representation_pretrain none \
  --cmsr_pretrain_epochs 1 --cmsr_supervised_smoke \
  --cmsr_output_dir "$ROOT/$TASK/base_supervised" \
  2>&1 | tee "$ROOT/$TASK/base_supervised.log"

python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original \
  --representation_pretrain temporal_masked_recovery \
  --cmsr_pretrain_epochs 1 --cmsr_supervised_smoke \
  --cmsr_pretrain_checkpoint \
  "$ROOT/$TASK/temporal_pretrain/temporal_recovery_pretrain_final.pt" \
  --cmsr_output_dir "$ROOT/$TASK/temporal_supervised" \
  2>&1 | tee "$ROOT/$TASK/temporal_supervised.log"

python -u main.py \
  --gpu "$GPU" --feats 2 --action "$TASK" --multi_modality \
  --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original --representation_pretrain cmsr \
  --cmsr_pretrain_epochs 1 --cmsr_supervised_smoke \
  --cmsr_pretrain_checkpoint "$ROOT/$TASK/cmsr_pretrain/cmsr_pretrain_final.pt" \
  --cmsr_output_dir "$ROOT/$TASK/cmsr_supervised" \
  2>&1 | tee "$ROOT/$TASK/cmsr_supervised.log"

python tools/summarize_cmsr_smoke.py \
  --root "$ROOT" --output_dir "$REPORT_ROOT"
