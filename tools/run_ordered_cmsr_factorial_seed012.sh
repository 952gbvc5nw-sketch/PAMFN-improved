#!/usr/bin/env bash
set -euo pipefail

GPU_LIST="${GPU_LIST:-0 1 2 3 4 5}"
SEEDS="${SEEDS:-0 1 2}"
ROOT="${ROOT:-results/ordered_cmsr_factorial_seed012}"
REPORT_ROOT="${REPORT_ROOT:-reports/ordered_cmsr_factorial_seed012}"
SMOKE_ROOT="${SMOKE_ROOT:-results/ordered_cmsr_factorial_smoke}"
HISTORICAL_ROOT="${HISTORICAL_ROOT:-../PAMFN-cmsr-historical-revalidation/results/cmsr_historical_revalidation}"
HISTORICAL_SEED0_PRETRAIN_ROOT="${HISTORICAL_SEED0_PRETRAIN_ROOT:-../PAMFN-cmsr-historical-revalidation/results/cmsr_mechanism_seed0}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
read -r -a GPUS <<< "$GPU_LIST"
read -r -a REQUESTED_SEEDS <<< "$SEEDS"

if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "ORDERED_CMSR_GPU_LIST_EMPTY"
  exit 2
fi
required=(
  ORDERED_CMSR_FACTORIAL_DESIGN.md
  main.py
  pipeline_cmsr_score_priority.py
  tools/run_ordered_cmsr_factorial_task.py
  tools/summarize_ordered_cmsr_factorial.py
  tools/run_ordered_cmsr_factorial_smoke.sh
  tools/run_ordered_cmsr_factorial_seed012.sh
  tests/test_ordered_cmsr_factorial.py
)
for source in "${required[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "ORDERED_CMSR_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ORDERED_CMSR_TRACKED_SOURCE_DIRTY"
  git status --short --untracked-files=no
  exit 2
fi
if ! grep -q "ORDERED_CMSR_FACTORIAL_SMOKE_PASS" "$SMOKE_ROOT/launcher.log"; then
  echo "ORDERED_CMSR_FORMAL_REQUIRES_SMOKE_PASS"
  exit 2
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT" "$REPORT_ROOT/audit_ids"
python -m unittest tests.test_ordered_cmsr_factorial -v \
  2>&1 | tee "$REPORT_ROOT/unit_tests.log"
python tools/build_cmsr_historical_audit_ids.py \
  --output_dir "$REPORT_ROOT/audit_ids"
git rev-parse HEAD > "$REPORT_ROOT/git_commit.txt"
git status --short --untracked-files=no > "$REPORT_ROOT/tracked_status.txt"

for seed in "${REQUESTED_SEEDS[@]}"; do
  launcher_dir="$ROOT/seed${seed}/task_launchers"
  mkdir -p "$launcher_dir"
  pids=()
  for ((worker=0; worker<${#GPUS[@]}; worker++)); do
    gpu="${GPUS[$worker]}"
    (
      for ((index=worker; index<${#TASKS[@]}; index+=${#GPUS[@]})); do
        task="${TASKS[$index]}"
        case "$task" in
          TES|PCS|Clubs) epochs=100 ;;
          Ball) epochs=500 ;;
          Hoop) epochs=300 ;;
          Ribbon) epochs=20 ;;
          *) echo "UNKNOWN_TASK: $task"; exit 2 ;;
        esac
        pretrain=""
        if [[ "$seed" == "0" ]]; then
          candidate="$HISTORICAL_SEED0_PRETRAIN_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
        else
          candidate="$HISTORICAL_ROOT/seed${seed}/$task/pretrain/cmsr_pretrain_final.pt"
        fi
        if [[ -f "$candidate" ]]; then
          pretrain="$candidate"
        fi
        args=(
          python -u tools/run_ordered_cmsr_factorial_task.py
          --action "$task"
          --gpu "$gpu"
          --seed "$seed"
          --epochs "$epochs"
          --root "$ROOT"
          --audit_ids "$REPORT_ROOT/audit_ids/audit_ids_${task}.json"
        )
        if [[ -n "$pretrain" ]]; then
          args+=(--pretrain_checkpoint "$pretrain")
        fi
        if [[ "$RESUME" == "1" ]]; then
          args+=(--resume)
        fi
        "${args[@]}"
      done
    ) > "$launcher_dir/seed${seed}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
    echo "WORKER_LAUNCH seed=$seed gpu=$gpu pid=$!"
  done
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      echo "WORKER_FAILED seed=$seed pid=$pid"
      failed=1
    fi
  done
  if [[ "$failed" == "1" ]]; then
    echo "ORDERED_CMSR_SEED_INCOMPLETE seed=$seed"
    exit 1
  fi
done

python tools/summarize_ordered_cmsr_factorial.py \
  --root "$ROOT" \
  --output_dir "$REPORT_ROOT" \
  --seeds "${REQUESTED_SEEDS[@]}"
cat "$REPORT_ROOT/decision.json"
