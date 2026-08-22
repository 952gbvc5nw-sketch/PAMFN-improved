#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
INPUT_ROOT="${INPUT_ROOT:-results/scorer_stage_a_seed0}"
OUTPUT_DIR="${OUTPUT_DIR:-reports/fstes_mechanism}"

source_dirty="$(
  git status --porcelain --untracked-files=all \
    | grep -Ev '^\?\? (results|reports|splits)/' || true
)"
if [[ -n "$source_dirty" ]]; then
  echo FSTES_COUNTERFACTUAL_FORBIDDEN_DIRTY_WORKTREE
  echo "$source_dirty"
  exit 2
fi
if [[ "$(git rev-parse HEAD 2>/dev/null || true)" == "" ]]; then
  echo FSTES_COUNTERFACTUAL_GIT_COMMIT_UNAVAILABLE
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
python -u tools/evaluate_fstes_mechanism.py \
  --gpu "$GPU" \
  --input_root "$INPUT_ROOT" \
  --output_dir "$OUTPUT_DIR" \
  --num_permutations 20 \
  --fstes_eval_mode \
    full branch_off uniform_weight zero_fusion_state \
    temporal_shuffle_state cross_video_shuffle_state \
  2>&1 | tee "$OUTPUT_DIR/run.log"
