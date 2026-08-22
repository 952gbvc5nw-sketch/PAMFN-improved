#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-5}"
PRETRAIN_ROOT="${PRETRAIN_ROOT:-results/cmsr_mechanism_seed0}"
MECHANISM_REPORT="${MECHANISM_REPORT:-reports/cmsr_mechanism/mechanism_gate.json}"
ROOT="${ROOT:-results/cmsr_stage_a_seed0}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_stage_a}"
RESUME="${RESUME:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
METHODS=(base temporal cmsr)

required_sources=(
  main.py
  pipeline.py
  pipeline_cmsr.py
  models/cmsr.py
  tools/run_cmsr_stage_a_seed0.sh
  tools/summarize_cmsr_stage_a.py
)

git rev-parse HEAD >/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "CMSR_STAGE_A_FORBIDDEN_TRACKED_CHANGES"
  git status --short
  exit 2
fi
for source in "${required_sources[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_STAGE_A_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
python - "$MECHANISM_REPORT" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    decision = json.load(handle).get("decision")
if decision != "CMSR_MECHANISM_PASS":
    raise SystemExit("CMSR_STAGE_A_REQUIRES_MECHANISM_PASS: " + str(decision))
PY

mkdir -p "$ROOT" "$REPORT_ROOT"
echo "CMSR Legacy Stage A: GPU=$GPU seed=0 methods=Base/Temporal/CMSR"
echo "This script runs 18 Legacy scoring jobs and stops before Stage B."

for task in "${TASKS[@]}"; do
  temporal_checkpoint="$PRETRAIN_ROOT/$task/temporal_pretrain/temporal_recovery_pretrain_final.pt"
  cmsr_checkpoint="$PRETRAIN_ROOT/$task/cmsr_pretrain/cmsr_pretrain_final.pt"
  [[ -f "$temporal_checkpoint" ]] || {
    echo "MISSING_TEMPORAL_CHECKPOINT: $temporal_checkpoint"
    exit 2
  }
  [[ -f "$cmsr_checkpoint" ]] || {
    echo "MISSING_CMSR_CHECKPOINT: $cmsr_checkpoint"
    exit 2
  }

  for method in "${METHODS[@]}"; do
    destination="$ROOT/$task/$method"
    mkdir -p "$destination"
    if [[ "$RESUME" == "1" ]] \
        && [[ -f "$destination/stage_a_result.json" ]]; then
      echo "SKIP complete: task=$task method=$method"
      continue
    fi

    mode="none"
    checkpoint=""
    if [[ "$method" == "temporal" ]]; then
      mode="temporal_masked_recovery"
      checkpoint="$temporal_checkpoint"
    elif [[ "$method" == "cmsr" ]]; then
      mode="cmsr"
      checkpoint="$cmsr_checkpoint"
    fi

    command=(
      python -u main.py
      --gpu "$GPU" --feats 2 --action "$task" --multi_modality
      --seed 0 --eval_protocol legacy --quality_aux_mode none
      --scorer_mode original --representation_pretrain "$mode"
      --cmsr_stage_a --cmsr_output_dir "$destination"
    )
    if [[ -n "$checkpoint" ]]; then
      command+=(--cmsr_pretrain_checkpoint "$checkpoint")
    fi
    "${command[@]}" 2>&1 | tee "$destination/train.log"
  done
done

python tools/summarize_cmsr_stage_a.py \
  --root "$ROOT" --output_dir "$REPORT_ROOT"

decision="$(python -c "import json; print(json.load(open('$REPORT_ROOT/stage_a_gate.json'))['decision'])")"
echo "$decision"
if [[ "$decision" == "CMSR_SCREEN_PASS" ]]; then
  echo "Stage A passed. Stop and return results before Ordered + CMSR Stage B."
else
  echo "Stage A did not pass. Stop and return results; do not run Stage B."
fi
