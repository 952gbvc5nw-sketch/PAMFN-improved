#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/cmsr_mechanism_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_mechanism}"
SMOKE_REPORT="${SMOKE_REPORT:-reports/cmsr/smoke_test.md}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)

required_sources=(
  main.py
  pipeline_cmsr.py
  models/cmsr.py
  tools/run_cmsr_mechanism_seed0.sh
  tools/summarize_cmsr_mechanism.py
)

git rev-parse HEAD >/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "CMSR_FORMAL_FORBIDDEN_TRACKED_CHANGES"
  git status --short
  exit 2
fi
for source in "${required_sources[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_FORMAL_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
if [[ ! -f "$SMOKE_REPORT" ]] || ! grep -q 'CMSR_SMOKE_PASS' "$SMOKE_REPORT"; then
  echo "CMSR_FORMAL_REQUIRES_PASSED_SMOKE: $SMOKE_REPORT"
  exit 2
fi

mkdir -p "$ROOT" "$REPORT_ROOT"
echo "CMSR formal mechanism screen: GPU=$GPU seed=0 epochs=50"
echo "This script stops after the mechanism gate; it never starts Legacy Stage A."

is_complete() {
  local directory="$1"
  local checkpoint="$2"
  [[ -f "$directory/$checkpoint" ]] \
    && [[ -f "$directory/pretrain_trace.json" ]] \
    && [[ -f "$directory/pretrain_loss_history.jsonl" ]] \
    && [[ "$(wc -l < "$directory/pretrain_loss_history.jsonl")" -eq 50 ]] \
    && grep -q '"epoch": 49' "$directory/pretrain_loss_history.jsonl"
}

for task in "${TASKS[@]}"; do
  task_root="$ROOT/$task"
  temporal_dir="$task_root/temporal_pretrain"
  cmsr_dir="$task_root/cmsr_pretrain"
  mechanism_dir="$task_root/mechanism"
  mkdir -p "$task_root"

  if [[ "$RESUME" == "1" ]] \
      && is_complete "$temporal_dir" "temporal_recovery_pretrain_final.pt"; then
    echo "SKIP complete: task=$task mode=temporal_masked_recovery"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original \
      --representation_pretrain temporal_masked_recovery \
      --cmsr_pretrain_epochs 50 \
      --cmsr_output_dir "$temporal_dir" \
      2>&1 | tee "$task_root/temporal_pretrain.log"
  fi

  if [[ "$RESUME" == "1" ]] \
      && is_complete "$cmsr_dir" "cmsr_pretrain_final.pt"; then
    echo "SKIP complete: task=$task mode=cmsr"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original \
      --representation_pretrain cmsr \
      --cmsr_pretrain_epochs 50 \
      --cmsr_output_dir "$cmsr_dir" \
      2>&1 | tee "$task_root/cmsr_pretrain.log"
  fi

  if [[ "$RESUME" == "1" ]] \
      && [[ -f "$mechanism_dir/mechanism_metrics.json" ]]; then
    echo "SKIP complete: task=$task mechanism audit"
  else
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain none \
      --cmsr_mechanism_audit \
      --cmsr_temporal_checkpoint \
      "$temporal_dir/temporal_recovery_pretrain_final.pt" \
      --cmsr_pretrain_checkpoint "$cmsr_dir/cmsr_pretrain_final.pt" \
      --cmsr_output_dir "$mechanism_dir" \
      2>&1 | tee "$task_root/mechanism.log"
  fi
done

python tools/summarize_cmsr_mechanism.py \
  --root "$ROOT" --output_dir "$REPORT_ROOT"

decision="$(python -c "import json; print(json.load(open('$REPORT_ROOT/mechanism_gate.json'))['decision'])")"
echo "$decision"
if [[ "$decision" == "CMSR_MECHANISM_PASS" ]]; then
  echo "Mechanism gate passed. Stop here and return results for review before Legacy Stage A."
else
  echo "Mechanism gate failed. Stop CMSR and do not run Legacy Stage A."
fi
