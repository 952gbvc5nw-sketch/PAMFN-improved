#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU:-5}"
RUN_ROOT="${RUN_ROOT:-results/cross_relation_short20_seed0}"
RUN_NAMES=(independent relation_1e-4 relation_5e-4 relation_1e-3)
RELATION_WEIGHTS=(0 0.0001 0.0005 0.001)

mkdir -p "$RUN_ROOT"
for run_name in "${RUN_NAMES[@]}"; do
  output_dir="$RUN_ROOT/$run_name"
  if [[ -e "$output_dir/joint_history.jsonl" ]]; then
    echo "Refusing to overwrite existing run: $output_dir" >&2
    exit 2
  fi
  mkdir -p "$output_dir"
done
: > "$RUN_ROOT/run_status.tsv"

for index in "${!RUN_NAMES[@]}"; do
  run_name="${RUN_NAMES[$index]}"
  relation_weight="${RELATION_WEIGHTS[$index]}"
  output_dir="$RUN_ROOT/$run_name"
  relation_enabled=false
  if [[ "$relation_weight" != "0" ]]; then
    relation_enabled=true
  fi

  echo -e "$run_name\t$GPU_ID\trunning" >> "$RUN_ROOT/run_status.tsv"
  echo "Starting run=$run_name gpu=$GPU_ID output=$output_dir"
  "$PYTHON_BIN" -u main_joint_quality.py \
    --gpu "$GPU_ID" \
    --actions Ball Clubs Hoop Ribbon \
    --quality_mode joint_independent \
    --joint_epochs 20 \
    --cross_relation_loss "$relation_enabled" \
    --relation_weight "$relation_weight" \
    --seed 0 \
    --output_dir "$output_dir" \
    > "$output_dir/train.log" 2>&1

  line_count="$(wc -l < "$output_dir/joint_history.jsonl")"
  if [[ "$line_count" -ne 20 ]]; then
    echo "$run_name produced $line_count epochs, expected 20" >&2
    exit 3
  fi
  test -s "$output_dir/best_macro_common.pt"
  test -s "$output_dir/last_common.pt"
  echo -e "$run_name\t$GPU_ID\tcompleted" >> "$RUN_ROOT/run_status.tsv"
  echo "Completed: $run_name"
done

"$PYTHON_BIN" tools/summarize_cross_relation_short_screen.py \
  --root "$RUN_ROOT" \
  --output-dir "$RUN_ROOT" \
  --expected-epochs 20
echo "Cross-relation short screen complete: $RUN_ROOT"
