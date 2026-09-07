#!/usr/bin/env bash
set -euo pipefail

GPU_LIST="${GPU_LIST:-0 1 2 3 4 5}"
SEEDS="${SEEDS:-0 1 2}"
ROOT="${ROOT:-results/cmsr_historical_revalidation}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_historical_revalidation}"
SMOKE_ROOT="${SMOKE_ROOT:-results/cmsr_historical_smoke}"
HISTORICAL_PRETRAIN_ROOT="${HISTORICAL_PRETRAIN_ROOT:-results/cmsr_mechanism_seed0}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
read -r -a GPUS <<< "$GPU_LIST"
read -r -a REQUESTED_SEEDS <<< "$SEEDS"

if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "CMSR_HISTORICAL_GPU_LIST_EMPTY"
  exit 2
fi
required=(
  manifests/cmsr_historical_5of6_seed0.json
  tools/build_cmsr_historical_provenance.py
  tools/build_cmsr_historical_audit_ids.py
  tools/run_cmsr_historical_task.py
  tools/summarize_cmsr_historical_revalidation.py
  tools/run_cmsr_historical_revalidation.sh
  tests/test_cmsr_historical_revalidation.py
)
for source in "${required[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_HISTORICAL_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "CMSR_HISTORICAL_TRACKED_SOURCE_DIRTY"
  git status --short --untracked-files=no
  exit 2
fi
if ! grep -q "CMSR_HISTORICAL_SMOKE_PASS" "$SMOKE_ROOT/launcher.log"; then
  echo "CMSR_HISTORICAL_FORMAL_REQUIRES_SMOKE_PASS"
  exit 2
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT" "$REPORT_ROOT/audit_ids"
python tools/build_cmsr_historical_provenance.py \
  --output "$REPORT_ROOT/provenance.json"
python -m unittest tests.test_cmsr_historical_revalidation -v \
  2>&1 | tee "$REPORT_ROOT/unit_tests.log"
python tools/build_cmsr_historical_audit_ids.py \
  --output_dir "$REPORT_ROOT/audit_ids"

for seed in "${REQUESTED_SEEDS[@]}"; do
  launcher_dir="$ROOT/seed${seed}/task_launchers"
  mkdir -p "$launcher_dir"
  pids=()
  for ((worker=0; worker<${#GPUS[@]}; worker++)); do
    gpu="${GPUS[$worker]}"
    (
      for ((index=worker; index<${#TASKS[@]}; index+=${#GPUS[@]})); do
        task="${TASKS[$index]}"
        args=(
          python -u tools/run_cmsr_historical_task.py
          --action "$task" --gpu "$gpu" --seed "$seed"
          --root "$ROOT"
          --audit_ids "$REPORT_ROOT/audit_ids/audit_ids_${task}.json"
          --historical_seed0_pretrain_root "$HISTORICAL_PRETRAIN_ROOT"
        )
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
    echo "CMSR_HISTORICAL_SEED_INCOMPLETE seed=$seed"
    exit 1
  fi
  python tools/summarize_cmsr_historical_revalidation.py \
    --root "$ROOT" --output_dir "$REPORT_ROOT" \
    --seeds "${REQUESTED_SEEDS[@]}"
done

python tools/summarize_cmsr_historical_revalidation.py \
  --root "$ROOT" --output_dir "$REPORT_ROOT" \
  --seeds "${REQUESTED_SEEDS[@]}"
cat "$REPORT_ROOT/decision.json"
