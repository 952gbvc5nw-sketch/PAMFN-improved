#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-3}"
MECHANISM_ROOT="${MECHANISM_ROOT:-results/cmsr_mechanism_seed0}"
STAGE_A_ROOT="${STAGE_A_ROOT:-results/cmsr_stage_a_seed0}"
ROOT="${ROOT:-results/cmsr_transfer_diagnosis_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_transfer}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
FROZEN_MODES=(base temporal_recovery cmsr)

required_sources=(
  main.py
  pipeline.py
  pipeline_cmsr.py
  pipeline_cmsr_transfer.py
  models/cmsr.py
  tools/audit_cmsr_transfer_assets.py
  tools/run_cmsr_transfer_diagnosis_seed0.sh
  tools/summarize_cmsr_transfer.py
)

git rev-parse HEAD >/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "CMSR_TRANSFER_FORBIDDEN_TRACKED_CHANGES"
  git status --short
  exit 2
fi
for source in "${required_sources[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_TRANSFER_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
echo "CMSR transfer diagnosis: GPU=$GPU seed=0"
echo "This script performs Stage 0 and Stage A only; it never implements or runs SPCA."

python tools/audit_cmsr_transfer_assets.py \
  --mechanism_root "$MECHANISM_ROOT" \
  --stage_a_root "$STAGE_A_ROOT" \
  --replay_root "$ROOT/replay" \
  --output_dir "$REPORT_ROOT"

for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  historical_result="$STAGE_A_ROOT/$task/cmsr/stage_a_result.json"
  historical_best="$STAGE_A_ROOT/$task/cmsr/best_coef.pt"
  destination="$ROOT/replay/$task"
  mkdir -p "$destination"
  if [[ "$RESUME" == "1" ]] \
      && [[ -f "$destination/replay_final.pt" ]] \
      && python - "$destination/replay_result.json" <<'PY'
import json
import sys
try:
    value = json.load(open(sys.argv[1], "r", encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if value.get("exact_replay") is True else 1)
PY
  then
    echo "SKIP exact replay: task=$task"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_transfer_operation replay \
      --cmsr_transfer_output_dir "$destination" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_historical_result "$historical_result" \
      --cmsr_transfer_supervised_best_checkpoint "$historical_best" \
      2>&1 | tee "$destination/replay.log"
  fi
done

# The second audit is a hard gate: all P0/P1/P2 assets must now be present.
python tools/audit_cmsr_transfer_assets.py \
  --mechanism_root "$MECHANISM_ROOT" \
  --stage_a_root "$STAGE_A_ROOT" \
  --replay_root "$ROOT/replay" \
  --output_dir "$REPORT_ROOT"
python - "$REPORT_ROOT/asset_gate.json" <<'PY'
import json
import sys
value = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if value.get("decision") != "READY":
    raise SystemExit("CMSR_TRANSFER_ASSET_GATE_NOT_READY")
PY

for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  historical_best="$STAGE_A_ROOT/$task/cmsr/best_coef.pt"
  final="$ROOT/replay/$task/replay_final.pt"
  ids="$REPORT_ROOT/audit_ids_$task.json"

  retention="$ROOT/retention/$task"
  mkdir -p "$retention"
  if [[ "$RESUME" == "1" ]] \
      && [[ -f "$retention/recovery_retention.json" ]]; then
    echo "SKIP retention: task=$task"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_transfer_operation recovery_retention \
      --cmsr_transfer_output_dir "$retention" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_supervised_best_checkpoint "$historical_best" \
      --cmsr_transfer_supervised_final_checkpoint "$final" \
      --cmsr_transfer_audit_ids "$ids" \
      2>&1 | tee "$retention/retention.log"
  fi
done

for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  temporal="$MECHANISM_ROOT/$task/temporal_pretrain/temporal_recovery_pretrain_final.pt"
  for mode in "${FROZEN_MODES[@]}"; do
    destination="$ROOT/frozen_probe/$task/$mode"
    mkdir -p "$destination"
    if [[ "$RESUME" == "1" ]] \
        && [[ -f "$destination/frozen_probe_result.json" ]]; then
      echo "SKIP frozen probe: task=$task mode=$mode"
      continue
    fi
    command=(
      python -u main.py
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality
      --seed 0 --eval_protocol legacy --quality_aux_mode none
      --scorer_mode original --representation_pretrain none
      --cmsr_transfer_operation frozen_probe
      --cmsr_transfer_output_dir "$destination"
      --cmsr_transfer_encoder_mode "$mode"
    )
    if [[ "$mode" == "temporal_recovery" ]]; then
      command+=(--cmsr_transfer_encoder_checkpoint "$temporal")
    elif [[ "$mode" == "cmsr" ]]; then
      command+=(--cmsr_transfer_encoder_checkpoint "$pretrain")
    fi
    "${command[@]}" 2>&1 | tee "$destination/train.log"
  done
done

for task in "${TASKS[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  historical_best="$STAGE_A_ROOT/$task/cmsr/best_coef.pt"
  final="$ROOT/replay/$task/replay_final.pt"
  conflict="$ROOT/conflict/$task"
  mkdir -p "$conflict"
  if [[ "$RESUME" == "1" ]] \
      && [[ -f "$conflict/gradient_conflict.json" ]]; then
    echo "SKIP gradient conflict: task=$task"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_transfer_operation gradient_conflict \
      --cmsr_transfer_output_dir "$conflict" \
      --cmsr_pretrain_checkpoint "$pretrain" \
      --cmsr_transfer_supervised_best_checkpoint "$historical_best" \
      --cmsr_transfer_supervised_final_checkpoint "$final" \
      --cmsr_transfer_batches 20 \
      2>&1 | tee "$conflict/conflict.log"
  fi
done

python tools/summarize_cmsr_transfer.py \
  --root "$ROOT" \
  --stage_a_root "$STAGE_A_ROOT" \
  --output_dir "$REPORT_ROOT"

decision="$(python -c "import json; print(json.load(open('$REPORT_ROOT/transfer_diagnosis_gate.json'))['decision'])")"
echo "$decision"
if [[ "$decision" == "CMSR_TRANSFER_DIAGNOSIS_PASS" ]]; then
  echo "Diagnostic gates passed. Stop and return results before implementing Stage B."
else
  echo "Diagnostic gates failed. Stop CMSR transfer work; do not implement SPCA."
fi
