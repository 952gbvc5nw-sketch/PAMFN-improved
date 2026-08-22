#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
MECHANISM_ROOT="${MECHANISM_ROOT:-results/cmsr_mechanism_seed0}"
OLD_REPORT_ROOT="${OLD_REPORT_ROOT:-reports/cmsr_transfer}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_score_priority}"
ROOT="${ROOT:-results/cmsr_score_priority_smoke_seed0}"
TASKS=(Ball Clubs)
MODES=(joint pcgrad norm_cap spca)

python - "$REPORT_ROOT/diagnostic_gate.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if not value.get("stage_c_allowed"):
    raise SystemExit("CMSR_STAGE_C_REQUIRES_DIAGNOSTIC_PASS")
PY
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  ids="$OLD_REPORT_ROOT/audit_ids_$task.json"
  for mode in "${MODES[@]}"; do
    destination="$ROOT/$mode/$task"
    mkdir -p "$destination"
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --epochs 1 --eval_protocol legacy \
      --quality_aux_mode none --scorer_mode original \
      --representation_pretrain none \
      --cmsr_score_priority_operation stage_c \
      --cmsr_score_priority_mode "$mode" \
      --cmsr_score_priority_steps 2 \
      --cmsr_score_priority_output_dir "$destination" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_audit_ids "$ids" \
      2>&1 | tee "$destination/smoke.log"
  done
done
python tools/summarize_cmsr_score_priority_smoke.py \
  --root "$ROOT" --output_dir "$REPORT_ROOT"

