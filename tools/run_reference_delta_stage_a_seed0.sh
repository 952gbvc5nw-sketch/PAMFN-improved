#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
ROOT="${ROOT:-results/reference_delta_stage_a_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/reference_delta}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
MODES=(
  absolute global_delta progressive_mixed_delta
  progressive_multimodal_delta
)

source_dirty="$(
  git status --porcelain --untracked-files=all \
    | grep -Ev '^\?\? (results|reports|splits|reference_banks)/' || true
)"
if [[ -n "$source_dirty" ]]; then
  echo REFERENCE_DELTA_FORMAL_FORBIDDEN_DIRTY_WORKTREE
  echo "$source_dirty"
  exit 2
fi
git rev-parse HEAD >/dev/null

for task in "${TASKS[@]}"; do
  for mode in "${MODES[@]}"; do
    destination="$ROOT/$task/$mode"
    if [[ -f "$destination/final_metrics.json" ]]; then
      echo "SKIP complete: task=$task mode=$mode"
      continue
    fi
    mkdir -p "$destination"
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
      --seed 0 --eval_protocol legacy \
      --quality_aux_mode none --scorer_mode original \
      --score_mode "$mode" \
      --reference_delta_output_dir "$destination" \
      2>&1 | tee "$destination/train.log"
  done
  python tools/check_reference_delta_fairness.py \
    --root "$ROOT" --task "$task" \
    --output "$ROOT/$task/fairness_all_modes.json"
done

python tools/analyze_reference_delta.py \
  --input_root "$ROOT" --output_dir "$REPORT_ROOT"

decision="$(python - "$REPORT_ROOT/stage_a_gate.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["decision"])
PY
)"
echo "$decision"
if [[ "$decision" == "PMRDS_SCREEN_PASS" ]]; then
  echo "STOP: upload Stage A results before mechanism validation."
else
  echo "STOP: PMRDS mechanism/capacity/Stage B are forbidden."
fi

