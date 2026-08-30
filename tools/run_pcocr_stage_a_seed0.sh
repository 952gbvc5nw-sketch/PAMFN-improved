#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-results/pcocr_stage_a_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/pcocr}"
SMOKE_ROOT="${SMOKE_ROOT:-results/pcocr_smoke_seed0}"
RESUME="${RESUME:-0}"
GPU_LIST="${GPU_LIST:-0 1 2 3 4 5}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
read -r -a GPUS <<< "$GPU_LIST"

if [[ ${#GPUS[@]} -lt 1 ]]; then
  echo "GPU_LIST must contain at least one GPU index" >&2
  exit 2
fi
if [[ ! -f reports/pcocr/pair_coverage_gate.json ]] || \
   ! grep -q '"passed": true' reports/pcocr/pair_coverage_gate.json; then
  echo "PCOCR_PAIR_COVERAGE_GATE_MISSING_OR_FAILED" >&2
  exit 2
fi
if [[ ! -f "$SMOKE_ROOT/smoke_gate.json" ]] || \
   ! grep -q '"passed": true' "$SMOKE_ROOT/smoke_gate.json"; then
  echo "PCOCR_SMOKE_GATE_MISSING_OR_FAILED" >&2
  exit 2
fi

mkdir -p "$ROOT/task_launchers" "$REPORT_ROOT"

python tools/build_pcocr_provenance.py \
  --output reports/pcocr/provenance.json

worker() {
  local worker_id="$1"
  local gpu="${GPUS[$worker_id]}"
  local index task command
  for ((index=worker_id; index<${#TASKS[@]}; index+=${#GPUS[@]})); do
    task="${TASKS[$index]}"
    command=(python -u tools/run_pcocr_stage_a_task.py
      --task "$task" --gpu "$gpu" --seed 0 --root "$ROOT"
      --provenance reports/pcocr/provenance.json)
    if [[ "$RESUME" == "1" ]]; then
      command+=(--resume)
    fi
    echo "LAUNCH task=$task gpu=$gpu"
    "${command[@]}" \
      > "$ROOT/task_launchers/${task}_gpu${gpu}.log" 2>&1
    echo "FINISH task=$task gpu=$gpu"
  done
}

pids=()
for ((worker_id=0; worker_id<${#GPUS[@]}; worker_id++)); do
  worker "$worker_id" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" == "1" ]]; then
  echo "PCOCR_STAGE_A_TASK_FAILED" >&2
  exit 2
fi

python tools/summarize_pcocr_stage_a.py \
  --root "$ROOT" \
  --output_dir "$REPORT_ROOT"

echo "PCOCR_STAGE_A_FINISHED"
