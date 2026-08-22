#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/scorer_stage_a_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/scorer}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
MODES=(original segment_mean weighted_segment fusion_state)

source_dirty="$(
  git status --porcelain --untracked-files=all \
    | grep -Ev '^\?\? (results|reports|splits)/' || true
)"
if [[ -n "$source_dirty" ]]; then
  echo SCORER_FORMAL_FORBIDDEN_DIRTY_WORKTREE
  echo "$source_dirty"
  exit 2
fi
git rev-parse HEAD >/dev/null

for task in "${TASKS[@]}"; do
  for mode in "${MODES[@]}"; do
    destination="$ROOT/$task/$mode"
    if [[ -f "$destination/final_test_metrics.json" ]]; then
      echo "SKIP complete: task=$task mode=$mode"
      continue
    fi
    mkdir -p "$destination"
    resume_args=()
    if [[ "${RESUME:-0}" == "1" && -f "$destination/last.pt" ]]; then
      resume_args+=(--clean_resume)
      echo "RESUME partial: task=$task mode=$mode"
    fi
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol clean --split_seed 0 --val_ratio 0.2 \
      --clean_selection collapse_guarded_srcc \
      --quality_aux_mode none --scorer_mode "$mode" \
      "${resume_args[@]}" \
      --clean_output_dir "$destination" \
      2>&1 | tee "$destination/train.log"
  done
  python tools/check_scorer_fairness.py \
    --root "$ROOT" --task "$task" \
    --output "$ROOT/$task/fairness_all_modes.json"
done

python tools/summarize_scorer_stage_a.py \
  --input_root "$ROOT" --output_dir "$REPORT_ROOT"
