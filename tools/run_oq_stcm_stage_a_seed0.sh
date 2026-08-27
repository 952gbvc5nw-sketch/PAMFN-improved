#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

ROOT="${ROOT:-results/oq_stcm_stage_a_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/oq_stcm_stage_a_seed0}"
SMOKE_GATE="${SMOKE_GATE:-reports/oq_stcm_v2_cue_smoke/cue_smoke_gate.json}"
RESUME="${RESUME:-1}"
GPU_TEXT="${GPUS:-0 1 2 3 4 5}"
ACTIONS=(TES PCS Ball Clubs Hoop Ribbon)
read -r -a GPU_LIST <<< "$GPU_TEXT"

if [[ ${#GPU_LIST[@]} -ne ${#ACTIONS[@]} ]]; then
  echo "GPUS must contain exactly six GPU indices" >&2
  exit 2
fi
if [[ "$RESUME" != 0 && "$RESUME" != 1 ]]; then
  echo "RESUME must be 0 or 1" >&2
  exit 2
fi
if [[ -n "$(git status --short --untracked-files=no)" ]]; then
  echo "OQ_STCM_STAGE_A_FORBIDDEN_DIRTY_TRACKED_WORKTREE" >&2
  git status --short --untracked-files=no >&2
  exit 2
fi
if [[ ! -f "$SMOKE_GATE" ]]; then
  echo "OQ-STCM smoke gate not found: $SMOKE_GATE" >&2
  exit 2
fi

mkdir -p "$ROOT/task_launchers" "$REPORT_ROOT"
python -m py_compile \
  main.py pipeline.py datasets.py \
  models/pamfn.py models/temporal_cue.py \
  tools/run_oq_stcm_stage_a_task.py \
  tools/summarize_oq_stcm_stage_a.py
python -m unittest \
  tests.test_oq_stcm_v2 \
  tests.test_oq_stcm_cue \
  tests.test_oq_stcm_stage_a \
  2>&1 | tee "$REPORT_ROOT/preflight_tests.log"

pids=()
for index in "${!ACTIONS[@]}"; do
  action="${ACTIONS[$index]}"
  gpu="${GPU_LIST[$index]}"
  log="$ROOT/task_launchers/${action}_gpu${gpu}.log"
  command=(
    python -u tools/run_oq_stcm_stage_a_task.py
    --action "$action"
    --gpu "$gpu"
    --seed 0
    --output_root "$ROOT"
    --smoke_gate "$SMOKE_GATE"
  )
  if [[ "$RESUME" == 1 ]]; then
    command+=(--resume)
  fi
  "${command[@]}" > "$log" 2>&1 &
  pids+=("$!")
  echo "LAUNCHED action=$action gpu=$gpu pid=$! log=$log"
done

failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "TASK_FAILED action=${ACTIONS[$index]} pid=${pids[$index]}" >&2
    failed=1
  else
    echo "TASK_FINISHED action=${ACTIONS[$index]} pid=${pids[$index]}"
  fi
done
if [[ "$failed" != 0 ]]; then
  echo "OQ_STCM_STAGE_A_INCOMPLETE" >&2
  exit 1
fi

python tools/summarize_oq_stcm_stage_a.py \
  --input_root "$ROOT" \
  --output_dir "$REPORT_ROOT" \
  2>&1 | tee "$REPORT_ROOT/summarize.log"

echo "OQ-STCM Stage A finished."
echo "Results: $ROOT"
echo "Report: $REPORT_ROOT/stage_a_summary.md"
