#!/usr/bin/env bash
set -euo pipefail

GPUS_VALUE="${GPUS:-0 1 2 3 5}"
ROOT="${ROOT:-results/cmsr_isolated_rerun}"
REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_isolated_rerun}"
AUDIT_ROOT="${AUDIT_ROOT:-reports/cmsr_transfer}"
RESUME="${RESUME:-1}"
RUN_SEED2="${RUN_SEED2:-1}"
TASKS=(TES PCS Ball Clubs Hoop Ribbon)
read -r -a GPU_LIST <<< "$GPUS_VALUE"
SOURCES=(
  main.py pipeline_cmsr.py pipeline_cmsr_transfer.py
  pipeline_cmsr_score_priority.py models/cmsr.py models/pamfn.py
  utils/reproducibility.py tools/check_cmsr_normcap_runtime.py
  tools/validate_cmsr_pretrain_manifest.py
  tools/audit_cmsr_pretrain_manifests.py
  tools/audit_cmsr_isolated_rerun.py
  tools/derive_cmsr_static_scale.py tools/summarize_cmsr_normcap.py
  tools/run_cmsr_isolated_smoke.sh tools/run_cmsr_isolated_rerun.sh
)

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$ROOT" "$REPORT_ROOT"
[[ ${#GPU_LIST[@]} -ge 1 && ${#GPU_LIST[@]} -le 6 ]] || {
  echo "CMSR_ISOLATED_GPUS_MUST_CONTAIN_1_TO_6_INDICES"; exit 2;
}
[[ " ${GPU_LIST[*]} " != *" 4 "* ]] || {
  echo "CMSR_ISOLATED_GPU4_FORBIDDEN_BY_CURRENT_CAPACITY"; exit 2;
}
[[ "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" \
    -eq ${#GPU_LIST[@]} ]] || {
  echo "CMSR_ISOLATED_GPUS_MUST_BE_UNIQUE"; exit 2;
}
git rev-parse HEAD >/dev/null
git diff --quiet
git diff --cached --quiet
for source in "${SOURCES[@]}"; do
  git ls-files --error-unmatch "$source" >/dev/null 2>&1 || {
    echo "CMSR_ISOLATED_SOURCE_NOT_COMMITTED: $source"; exit 2;
  }
done
python - "$REPORT_ROOT/isolated_smoke_gate.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("decision") != "CMSR_ISOLATED_SMOKE_PASS":
    raise SystemExit("CMSR_ISOLATED_FORMAL_REQUIRES_SMOKE_PASS")
PY

CURRENT_COMMIT="$(git rev-parse HEAD)"

pretrain_valid() {
  local checkpoint="$1" task="$2" seed="$3"
  [[ -f "$checkpoint" ]] || return 1
  python tools/validate_cmsr_pretrain_manifest.py \
    --checkpoint "$checkpoint" --task "$task" --seed "$seed" \
    --feats 2 --pretrain_epochs 50 >/dev/null 2>&1
}

result_valid() {
  local result="$1" task="$2" seed="$3" method="$4"
  [[ -f "$result" ]] || return 1
  python - "$result" "$task" "$seed" "$method" "$CURRENT_COMMIT" <<'PY'
import json, sys
path, task, seed, method, commit = sys.argv[1:]
value = json.load(open(path, encoding="utf-8"))
checks = (
    value.get("task") == task,
    value.get("seed") == int(seed),
    value.get("mode") == method,
    value.get("git_commit") == commit,
    value.get("smoke_optimizer_steps") == 0,
    bool(value.get("supervised_score_rng_trace_hash")),
)
raise SystemExit(0 if all(checks) else 1)
PY
}

ensure_pretrain() {
  local seed="$1" task="$2" gpu="$3"
  local directory="$ROOT/seed$seed/pretrain/$task"
  local checkpoint="$directory/cmsr_pretrain_final.pt"
  mkdir -p "$directory"
  if [[ "$RESUME" == "1" ]] && pretrain_valid "$checkpoint" "$task" "$seed"; then
    echo "SKIP manifest-validated pretrain: seed=$seed task=$task"
  else
    python -u main.py \
      --gpu "$gpu" --feats 2 --action "$task" --multi_modality \
      --seed "$seed" --eval_protocol legacy --quality_aux_mode none \
      --scorer_mode original --representation_pretrain cmsr \
      --cmsr_pretrain_epochs 50 --cmsr_output_dir "$directory" \
      2>&1 | tee "$directory/pretrain.log"
    python tools/validate_cmsr_pretrain_manifest.py \
      --checkpoint "$checkpoint" --task "$task" --seed "$seed" \
      --feats 2 --pretrain_epochs 50
  fi
}

run_method() {
  local seed="$1" task="$2" gpu="$3" method="$4" static_scale="$5"
  local seed_root="$ROOT/seed$seed"
  local destination="$seed_root/$method/$task"
  local pretrain="$seed_root/pretrain/$task/cmsr_pretrain_final.pt"
  local result="$destination/stage_c_result.json"
  mkdir -p "$destination"
  if [[ "$RESUME" == "1" ]] && result_valid \
      "$result" "$task" "$seed" "$method"; then
    echo "SKIP commit-validated result: seed=$seed task=$task method=$method"
    return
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
    --gpu "$gpu" --feats 2 --action "$task" --multi_modality \
    --seed "$seed" --eval_protocol legacy --quality_aux_mode none \
    --scorer_mode original --representation_pretrain none \
    --cmsr_score_priority_operation stage_c \
    --cmsr_score_priority_mode "$method" \
    --cmsr_score_priority_output_dir "$destination" \
    --cmsr_pretrain_checkpoint "$pretrain" \
    --cmsr_transfer_audit_ids "$AUDIT_ROOT/audit_ids_$task.json" \
    --cmsr_static_scale "$static_scale" --cmsr_lightweight_logging \
    "${args[@]}" 2>&1 | tee -a "$destination/train.log"
}

run_worker() {
  local seed="$1" gpu="$2" worker="$3" methods="$4" static_scale="$5"
  local index
  read -r -a METHOD_LIST <<< "$methods"
  for ((index=worker; index<${#TASKS[@]}; index+=${#GPU_LIST[@]})); do
    local task="${TASKS[$index]}"
    echo "TASK_START seed=$seed task=$task gpu=$gpu methods=$methods"
    ensure_pretrain "$seed" "$task" "$gpu"
    local method
    for method in "${METHOD_LIST[@]}"; do
      run_method "$seed" "$task" "$gpu" "$method" "$static_scale"
    done
    echo "TASK_FINISH seed=$seed task=$task gpu=$gpu methods=$methods"
  done
}

run_parallel() {
  local seed="$1" methods="$2" static_scale="$3" phase="$4"
  local directory="$ROOT/seed$seed/task_launchers"
  mkdir -p "$directory"
  local pids=() worker gpu
  for worker in "${!GPU_LIST[@]}"; do
    gpu="${GPU_LIST[$worker]}"
    run_worker "$seed" "$gpu" "$worker" "$methods" "$static_scale" \
      > "$directory/${phase}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
    echo "WORKER_LAUNCHED phase=$phase seed=$seed gpu=$gpu pid=$!"
  done
  local failed=0
  for worker in "${!pids[@]}"; do
    if ! wait "${pids[$worker]}"; then
      echo "WORKER_FAILED phase=$phase seed=$seed gpu=${GPU_LIST[$worker]}"
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
}

copy_seed_reports() {
  local seed="$1"
  for suffix in per_task macro paired_differences mse_robustness fairness effective_lambda gate decision; do
    local extension=csv
    [[ "$suffix" == gate ]] && extension=json
    [[ "$suffix" == decision ]] && extension=md
    cp "$REPORT_ROOT/seed${seed}_${suffix}.${extension}" \
      "$REPORT_ROOT/repaired_seed${seed}_${suffix}.${extension}"
  done
}

echo "REPAIRED SEED0 phase 1: Base/Pretrain-only/Norm-Cap"
run_parallel 0 "base pretrain_only norm_cap" 0.5 seed0_primary
python tools/derive_cmsr_static_scale.py \
  --seed0_root "$ROOT/seed0" --output_dir "$REPORT_ROOT"
STATIC_SCALE="$(python -c "import json; print(json.load(open('$REPORT_ROOT/static_scale.json'))['static_scale'])")"
cp "$REPORT_ROOT/static_scale_derivation.csv" \
  "$REPORT_ROOT/static_scale_repaired.csv"
cp "$REPORT_ROOT/static_scale.json" "$REPORT_ROOT/static_scale_repaired.json"
echo "REPAIRED SEED0 phase 2: post-hoc Static-Matched scale=$STATIC_SCALE"
run_parallel 0 "static_matched" "$STATIC_SCALE" seed0_static
python tools/summarize_cmsr_normcap.py \
  --root "$ROOT/seed0" --seed 0 --output_dir "$REPORT_ROOT"
copy_seed_reports 0

echo "REPAIRED SEED1: frozen scale=$STATIC_SCALE"
run_parallel 1 "base pretrain_only static_matched norm_cap" \
  "$STATIC_SCALE" seed1_formal
python tools/audit_cmsr_pretrain_manifests.py \
  --root "$ROOT" --seeds 0 1 \
  --output "$REPORT_ROOT/pretrain_manifest_audit.csv"
python tools/summarize_cmsr_normcap.py \
  --root "$ROOT/seed1" --seed 1 --output_dir "$REPORT_ROOT"
copy_seed_reports 1
SEED1_PASS="$(python -c "import json; print(json.load(open('$REPORT_ROOT/seed1_gate.json'))['passed'])")"
python - "$REPORT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
gate = json.load(open(root / "seed1_gate.json", encoding="utf-8"))
gate["decision"] = (
    "REPAIRED_NORMCAP_SEED1_PASS" if gate["passed"]
    else "REPAIRED_NORMCAP_SEED1_FAIL"
)
(root / "repaired_seed1_gate.json").write_text(
    json.dumps(gate, indent=2) + "\n", encoding="utf-8"
)
lines = [
    "# Repaired Norm-Cap Seed 1 decision", "", gate["decision"], "",
    "CMSR_FINAL_STOP" if not gate["passed"] else "Seed 2 is permitted.",
    "", "## Frozen gate checks", "",
] + [
    "- {}: {}".format(name, "PASS" if passed else "FAIL")
    for name, passed in gate["checks"].items()
]
(root / "repaired_seed1_decision.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)
PY
if [[ "$SEED1_PASS" != "True" ]]; then
  echo "REPAIRED_NORMCAP_SEED1_FAIL"
  echo "CMSR_FINAL_STOP"
  exit 0
fi
echo "REPAIRED_NORMCAP_SEED1_PASS"
if [[ "$RUN_SEED2" != "1" ]]; then
  echo "Seed1 passed; RUN_SEED2=$RUN_SEED2 so stop before seed2."
  exit 0
fi

echo "REPAIRED SEED2"
run_parallel 2 "base pretrain_only static_matched norm_cap" \
  "$STATIC_SCALE" seed2_formal
python tools/summarize_cmsr_normcap.py \
  --root "$ROOT/seed2" --seed 2 --output_dir "$REPORT_ROOT"
copy_seed_reports 2
echo "CMSR repaired Seed0/1/2 validation finished."
