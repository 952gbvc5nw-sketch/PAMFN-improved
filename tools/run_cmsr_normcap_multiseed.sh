#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-2}"
SEED0_ROOT="${SEED0_ROOT:-results/cmsr_score_priority_stage_c_seed0}"
AUDIT_ROOT="${AUDIT_ROOT:-reports/cmsr_transfer}"
ROOT="${ROOT:-results/cmsr_normcap_multiseed}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_normcap}"
SEED0_PER_TASK="${SEED0_PER_TASK:-reports/cmsr_score_priority/stage_c_per_task.csv}"
RESUME="${RESUME:-1}"
RUN_SEED2="${RUN_SEED2:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
METHODS=(base pretrain_only static_matched norm_cap)
SOURCES=(
  main.py pipeline_cmsr_score_priority.py
  tools/derive_cmsr_static_scale.py tools/summarize_cmsr_normcap.py
  tools/summarize_cmsr_normcap_final.py
  tools/run_cmsr_normcap_smoke.sh tools/run_cmsr_normcap_multiseed.sh
)

git rev-parse HEAD >/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "NORMCAP_CMSR_FORMAL_FORBIDDEN_TRACKED_CHANGES"
  git status --short --untracked-files=no
  exit 2
fi
for source in "${SOURCES[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "NORMCAP_CMSR_SOURCE_NOT_COMMITTED: $source"
    exit 2
  }
done
python - "$REPORT_ROOT/smoke_gate.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("decision") != "NORMCAP_CMSR_SMOKE_PASS":
    raise SystemExit("NORMCAP_CMSR_FORMAL_REQUIRES_SMOKE_PASS")
PY

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
python tools/derive_cmsr_static_scale.py \
  --seed0_root "$SEED0_ROOT" --output_dir "$REPORT_ROOT"
STATIC_SCALE="$(python -c "import json; print(json.load(open('$REPORT_ROOT/static_scale.json'))['static_scale'])")"

run_seed() {
  local seed="$1"
  local seed_root="$ROOT/seed$seed"
  echo "NORMCAP CMSR seed=$seed GPU=$GPU static_scale=$STATIC_SCALE"
  for task in "${TASKS[@]}"; do
    local pretrain_dir="$seed_root/pretrain/$task"
    local pretrain="$pretrain_dir/cmsr_pretrain_final.pt"
    mkdir -p "$pretrain_dir"
    if [[ "$RESUME" == "1" && -f "$pretrain" \
        && -f "$pretrain_dir/pretrain_trace.json" \
        && "$(wc -l < "$pretrain_dir/pretrain_loss_history.jsonl")" -eq 50 ]]; then
      echo "SKIP complete CMSR pretrain: seed=$seed task=$task"
    else
      python -u main.py \
        --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
        --seed "$seed" --eval_protocol legacy --quality_aux_mode none \
        --scorer_mode original --representation_pretrain cmsr \
        --cmsr_pretrain_epochs 50 --cmsr_output_dir "$pretrain_dir" \
        2>&1 | tee "$pretrain_dir/pretrain.log"
    fi

    local audit_ids="$AUDIT_ROOT/audit_ids_$task.json"
    [[ -f "$audit_ids" ]] || { echo "MISSING_AUDIT_IDS: $audit_ids"; exit 2; }
    for method in "${METHODS[@]}"; do
      local destination="$seed_root/$method/$task"
      mkdir -p "$destination"
      if [[ "$RESUME" == "1" && -f "$destination/stage_c_result.json" ]]; then
        echo "SKIP complete: seed=$seed task=$task method=$method"
        continue
      fi
      local args=()
      if [[ "$method" != "base" ]]; then
        args+=(--cmsr_fairness_reference \
          "$seed_root/base/$task/fairness_rng_schedule.pt")
      fi
      if [[ "$RESUME" == "1" && -f "$destination/last_resume.pt" ]]; then
        args+=(--cmsr_score_priority_resume)
      fi
      python -u main.py \
        --gpu "$GPU" --feats 2 --action "$task" --multi_modality \
        --seed "$seed" --eval_protocol legacy --quality_aux_mode none \
        --scorer_mode original --representation_pretrain none \
        --cmsr_score_priority_operation stage_c \
        --cmsr_score_priority_mode "$method" \
        --cmsr_score_priority_output_dir "$destination" \
        --cmsr_pretrain_checkpoint "$pretrain" \
        --cmsr_transfer_audit_ids "$audit_ids" \
        --cmsr_static_scale "$STATIC_SCALE" \
        --cmsr_lightweight_logging \
        "${args[@]}" 2>&1 | tee -a "$destination/train.log"
    done
  done
  python tools/summarize_cmsr_normcap.py \
    --root "$seed_root" --seed "$seed" --output_dir "$REPORT_ROOT"
}

run_seed 1
SEED1_DECISION="$(python -c "import json; print(json.load(open('$REPORT_ROOT/seed1_gate.json'))['decision'])")"
echo "$SEED1_DECISION"
if [[ "$SEED1_DECISION" != "NORMCAP_CMSR_SEED1_PASS" ]]; then
  echo "Seed1 failed the frozen gate. Stop permanently; seed2 is not run."
  exit 0
fi
if [[ "$RUN_SEED2" != "1" ]]; then
  echo "Seed1 passed; RUN_SEED2=$RUN_SEED2 so stop before seed2."
  exit 0
fi
run_seed 2
python tools/summarize_cmsr_normcap_final.py \
  --seed0_per_task "$SEED0_PER_TASK" \
  --seed1_root "$ROOT/seed1" --seed2_root "$ROOT/seed2" \
  --output_dir "$REPORT_ROOT"
echo "Norm-Capped CMSR multi-seed validation finished."
