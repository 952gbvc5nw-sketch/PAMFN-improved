#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_ROOT="${RUN_ROOT:-results/shared_quality_v1_short20_seed0_single_gpu}"
GPU_ID="${GPU:-5}"
MODES=(joint_independent hard_shared shared_residual)

for mode in "${MODES[@]}"; do
  output_dir="$RUN_ROOT/$mode"
  if [[ -e "$output_dir/joint_history.jsonl" ]]; then
    echo "Refusing to overwrite existing run: $output_dir" >&2
    exit 2
  fi
  mkdir -p "$output_dir"
done
: > "$RUN_ROOT/run_status.tsv"

for mode in "${MODES[@]}"; do
  output_dir="$RUN_ROOT/$mode"
  echo "Starting mode=$mode gpu=$GPU_ID output=$output_dir"
  echo -e "$mode\t$GPU_ID\trunning" >> "$RUN_ROOT/run_status.tsv"
  "$PYTHON_BIN" -u main_joint_quality.py \
    --gpu "$GPU_ID" \
    --actions Ball Clubs Hoop Ribbon \
    --quality_mode "$mode" \
    --joint_epochs 20 \
    --residual_rho 0.1 \
    --seed 0 \
    --output_dir "$output_dir" \
    > "$output_dir/train.log" 2>&1
  echo -e "$mode\t$GPU_ID\tcompleted" >> "$RUN_ROOT/run_status.tsv"
  echo "Completed: $mode"
done

"$PYTHON_BIN" tools/summarize_shared_quality_short_screen.py \
  --root "$RUN_ROOT" \
  --output-dir "$RUN_ROOT"
echo "Short screen complete: $RUN_ROOT"
