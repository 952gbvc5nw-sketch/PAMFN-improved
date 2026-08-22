#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
MECHANISM_ROOT="${MECHANISM_ROOT:-results/cmsr_mechanism_seed0}"
STAGE_A_ROOT="${STAGE_A_ROOT:-results/cmsr_stage_a_seed0}"
REPLAY_ROOT="${REPLAY_ROOT:-results/cmsr_transfer_diagnosis_seed0/replay}"
OLD_REPORT_ROOT="${OLD_REPORT_ROOT:-reports/cmsr_transfer}"
ROOT="${ROOT:-results/cmsr_score_priority_diagnostic_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_score_priority}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
SOURCES=(
  main.py
  pipeline_cmsr_score_priority.py
  tools/summarize_cmsr_score_priority.py
  tools/run_cmsr_score_priority_diagnostic.sh
)

for source in "${SOURCES[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_SCORE_PRIORITY_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
if ! git diff --quiet; then
  echo "CMSR_SCORE_PRIORITY_TRACKED_SOURCE_DIRTY"
  git status --short --untracked-files=no
  exit 2
fi
if ! git diff --cached --quiet; then
  echo "CMSR_SCORE_PRIORITY_STAGED_SOURCE_NOT_COMMITTED"
  git status --short --untracked-files=no
  exit 2
fi
git rev-parse HEAD >/dev/null
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"

python - "$OLD_REPORT_ROOT/diagnostic_gate.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if value.get("decision") != "CMSR_TRANSFER_DIAGNOSIS_PASS":
    raise SystemExit("CMSR_FROZEN_REPRESENTATION_GATE_NOT_PASSED")
PY

for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  best="$STAGE_A_ROOT/$task/cmsr/best_coef.pt"
  final="$REPLAY_ROOT/$task/replay_final.pt"
  ids="$OLD_REPORT_ROOT/audit_ids_$task.json"
  fresh="$ROOT/fresh/$task"
  material="$ROOT/material/$task"
  mkdir -p "$fresh" "$material"

  if [[ "$RESUME" == "1" \
      && -f "$fresh/fresh_decoder_reprobe.json" \
      && -f "$fresh/fresh_decoder_reprobe.csv" \
      && -f "$fresh/pretrain_final_fresh_decoder.pt" \
      && -f "$fresh/supervised_best_fresh_decoder.pt" \
      && -f "$fresh/supervised_final_fresh_decoder.pt" ]]; then
    echo "SKIP fresh decoder: task=$task"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_score_priority_operation fresh_reprobe \
      --cmsr_score_priority_output_dir "$fresh" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_supervised_best_checkpoint "$best" \
      --cmsr_transfer_supervised_final_checkpoint "$final" \
      --cmsr_transfer_audit_ids "$ids" \
      2>&1 | tee "$fresh/train.log"
  fi

  if [[ "$RESUME" == "1" \
      && -f "$material/material_conflict.json" \
      && -f "$material/material_conflict_per_batch.csv" \
      && -f "$material/material_conflict_by_module.csv" ]]; then
    echo "SKIP material conflict: task=$task"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_score_priority_operation material_audit \
      --cmsr_score_priority_output_dir "$material" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_supervised_best_checkpoint "$best" \
      --cmsr_transfer_supervised_final_checkpoint "$final" \
      --cmsr_transfer_audit_ids "$ids" \
      --cmsr_transfer_batches 20 \
      2>&1 | tee "$material/audit.log"
  fi
done

python tools/summarize_cmsr_score_priority.py \
  --stage diagnostic \
  --root "$ROOT" \
  --old_transfer_root "$OLD_REPORT_ROOT" \
  --output_dir "$REPORT_ROOT"
