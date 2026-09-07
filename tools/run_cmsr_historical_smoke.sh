#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
ROOT="${ROOT:-results/cmsr_historical_smoke}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_historical_revalidation}"
HISTORICAL_PRETRAIN_ROOT="${HISTORICAL_PRETRAIN_ROOT:-results/cmsr_mechanism_seed0}"
AUDIT_ROOT="$REPORT_ROOT/audit_ids"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT" "$AUDIT_ROOT"
python tools/build_cmsr_historical_provenance.py \
  --output "$REPORT_ROOT/provenance.json"
python -m unittest tests.test_cmsr_historical_revalidation -v
python tools/build_cmsr_historical_audit_ids.py --output_dir "$AUDIT_ROOT"

checkpoint="$HISTORICAL_PRETRAIN_ROOT/Ball/cmsr_pretrain/cmsr_pretrain_final.pt"
if [[ ! -f "$checkpoint" ]]; then
  echo "CMSR_HISTORICAL_SMOKE_REQUIRES_SEED0_PRETRAIN: $checkpoint"
  exit 2
fi

base="$ROOT/Ball/base"
norm="$ROOT/Ball/norm_cap"
mkdir -p "$base" "$norm"
python -u main.py \
  --gpu "$GPU" --feats 2 --action Ball --multi_modality \
  --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original --representation_pretrain none \
  --cmsr_stage_a --cmsr_output_dir "$base" \
  2>&1 | tee "$base/train.log"
python -u main.py \
  --gpu "$GPU" --feats 2 --action Ball --multi_modality \
  --seed 0 --epochs 1 --eval_protocol legacy --quality_aux_mode none \
  --scorer_mode original --representation_pretrain none \
  --cmsr_score_priority_operation stage_c \
  --cmsr_score_priority_mode norm_cap \
  --cmsr_score_priority_steps 2 \
  --cmsr_score_priority_output_dir "$norm" \
  --cmsr_pretrain_checkpoint "$checkpoint" \
  --cmsr_transfer_audit_ids "$AUDIT_ROOT/audit_ids_Ball.json" \
  2>&1 | tee "$norm/train.log"

python - "$base/stage_a_result.json" "$norm/stage_c_result.json" <<'PY'
import json, sys
base=json.load(open(sys.argv[1], encoding="utf-8"))
norm=json.load(open(sys.argv[2], encoding="utf-8"))
assert base["task"] == norm["task"] == "Ball"
assert base["seed"] == norm["seed"] == 0
assert norm["mode"] == "norm_cap"
assert norm["lambda_rec"] == 0.1
assert norm["recovery_gradient_cap"] == 0.5
assert norm["checkpoint_reload_state_max_abs_difference"] == 0.0
print("CMSR_HISTORICAL_SMOKE_PASS")
PY
