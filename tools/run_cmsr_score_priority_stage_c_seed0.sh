#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
MECHANISM_ROOT="${MECHANISM_ROOT:-results/cmsr_mechanism_seed0}"
STAGE_A_ROOT="${STAGE_A_ROOT:-results/cmsr_stage_a_seed0}"
REPLAY_ROOT="${REPLAY_ROOT:-results/cmsr_transfer_diagnosis_seed0/replay}"
OLD_REPORT_ROOT="${OLD_REPORT_ROOT:-reports/cmsr_transfer}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_score_priority}"
ROOT="${ROOT:-results/cmsr_score_priority_stage_c_seed0}"
RESUME="${RESUME:-1}"
TASKS_VALUE="${TASKS:-TES PCS Ball Clubs Hoop Ribbon}"
MODES_VALUE="${MODES:-joint pcgrad norm_cap spca}"
SUMMARIZE="${SUMMARIZE:-1}"
read -r -a TASK_LIST <<< "$TASKS_VALUE"
read -r -a MODE_LIST <<< "$MODES_VALUE"
SOURCES=(
  main.py
  pipeline_cmsr_score_priority.py
  tools/summarize_cmsr_score_priority.py
  tools/summarize_cmsr_score_priority_smoke.py
  tools/run_cmsr_score_priority_stage_c_seed0.sh
)

[[ ${#TASK_LIST[@]} -gt 0 ]] || {
  echo "CMSR_SCORE_PRIORITY_EMPTY_TASK_LIST"
  exit 2
}
[[ ${#MODE_LIST[@]} -gt 0 ]] || {
  echo "CMSR_SCORE_PRIORITY_EMPTY_MODE_LIST"
  exit 2
}
[[ "$SUMMARIZE" == "0" || "$SUMMARIZE" == "1" ]] || {
  echo "CMSR_SCORE_PRIORITY_INVALID_SUMMARIZE: $SUMMARIZE"
  exit 2
}
for task in "${TASK_LIST[@]}"; do
  case "$task" in
    TES|PCS|Ball|Clubs|Hoop|Ribbon) ;;
    *) echo "CMSR_SCORE_PRIORITY_INVALID_TASK: $task"; exit 2 ;;
  esac
done
for mode in "${MODE_LIST[@]}"; do
  case "$mode" in
    joint|pcgrad|norm_cap|spca) ;;
    *) echo "CMSR_SCORE_PRIORITY_INVALID_MODE: $mode"; exit 2 ;;
  esac
done
command -v flock >/dev/null 2>&1 || {
  echo "CMSR_SCORE_PRIORITY_FLOCK_NOT_FOUND"
  exit 2
}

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
python - "$REPORT_ROOT/diagnostic_gate.json" "$REPORT_ROOT/smoke_gate.json" <<'PY'
import json, sys
diagnostic = json.load(open(sys.argv[1], "r", encoding="utf-8"))
smoke = json.load(open(sys.argv[2], "r", encoding="utf-8"))
if not diagnostic.get("stage_c_allowed"):
    raise SystemExit("CMSR_STAGE_C_REQUIRES_DIAGNOSTIC_PASS")
if smoke.get("decision") != "CMSR_SCORE_PRIORITY_SMOKE_PASS":
    raise SystemExit("CMSR_STAGE_C_REQUIRES_SMOKE_PASS")
PY

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
echo "Stage C task subset: ${TASK_LIST[*]}"
echo "Stage C mode subset: ${MODE_LIST[*]}"
echo "Stage C GPU: $GPU root: $ROOT summarize: $SUMMARIZE"
for task in "${TASK_LIST[@]}"; do
  pretrain="$MECHANISM_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  ids="$OLD_REPORT_ROOT/audit_ids_$task.json"
  for mode in "${MODE_LIST[@]}"; do
    destination="$ROOT/$mode/$task"
    mkdir -p "$destination"
    (
      flock -n 9 || {
        echo "CMSR_SCORE_PRIORITY_OUTPUT_LOCKED: task=$task mode=$mode"
        exit 3
      }
      if [[ "$RESUME" == "1" \
          && -f "$destination/stage_c_result.json" ]]; then
        echo "SKIP complete: task=$task mode=$mode"
        exit 0
      fi
      resume_args=()
      if [[ "$RESUME" == "1" \
          && -f "$destination/last_resume.pt" ]]; then
        resume_args+=(--cmsr_score_priority_resume)
      fi
      python -u main.py \
        --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
        --seed 0 --eval_protocol legacy --quality_aux_mode none \
        --scorer_mode original --representation_pretrain none \
        --cmsr_score_priority_operation stage_c \
        --cmsr_score_priority_mode "$mode" \
        --cmsr_score_priority_output_dir "$destination" \
        --cmsr_pretrain_checkpoint "$pretrain" \
        --cmsr_transfer_audit_ids "$ids" \
        "${resume_args[@]}" \
        2>&1 | tee -a "$destination/train.log"
    ) 9>"$destination/.stage_c.lock"
  done
done

if [[ "$SUMMARIZE" == "1" ]]; then
  python tools/summarize_cmsr_score_priority.py \
    --stage stage_c \
    --root "$ROOT" \
    --stage_a_root "$STAGE_A_ROOT" \
    --replay_root "$REPLAY_ROOT" \
    --old_transfer_root "$OLD_REPORT_ROOT" \
    --output_dir "$REPORT_ROOT"
else
  echo "Stage C subset finished; aggregate summarization intentionally skipped."
fi
