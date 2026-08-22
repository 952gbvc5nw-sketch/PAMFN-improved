#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-5}"
GATE_ROOT="${GATE_ROOT:-results/clean_reproducibility_gate_v2}"
OUT="${OUT:-results/clean_v2/seed0}"
ACTIONS=(TES PCS Ball Clubs Hoop Ribbon)
METHODS=(base coral unordered ordered)

[[ -f reports/posthoc_checkpoint_diagnostic.csv ]] || {
  echo "Run stage A1 first: tools/run_posthoc_checkpoint_diagnostic.sh" >&2
  exit 1
}
for required in \
    "$GATE_ROOT/PCS/ordered_reproducibility.json" \
    "$GATE_ROOT/Ball/coral_reproducibility.json" \
    "$GATE_ROOT/Hoop/base_reproducibility.json" \
    "$GATE_ROOT/Ball/fairness_check.log"; do
  [[ -f "$required" ]] || {
    echo "Required reproducibility gate missing: $required" >&2
    exit 1
  }
done
grep -qF "FAIRNESS CHECK PASSED" \
  "$GATE_ROOT/Ball/fairness_check.log" || {
    echo "Fairness gate did not pass" >&2
    exit 1
  }

mkdir -p "$OUT"
for task in "${ACTIONS[@]}"; do
  for method in "${METHODS[@]}"; do
    aux="none"
    [[ "$method" == coral ]] && aux="coral"
    [[ "$method" == unordered ]] && aux="unordered_prototype"
    [[ "$method" == ordered ]] && aux="ordered_prototype"
    destination="$OUT/$task/$method"
    mkdir -p "$destination"
    if [[ -f "$destination/final_test_metrics.json" ]]; then
      for artifact in \
          final_test_predictions.csv fairness_trace.json \
          best_validation_collapse_guarded_srcc.pt last.pt \
          best_validation_mse.pt validation_history.jsonl; do
        [[ -f "$destination/$artifact" ]] || {
          echo "Completed marker has missing artifact: $destination/$artifact" >&2
          exit 1
        }
      done
      echo "SKIP completed: task=$task method=$method"
      continue
    fi
    if [[ -f "$destination/run_failed_by_score_collapse.json" ]]; then
      echo "SKIP recorded collapse failure: task=$task method=$method"
      continue
    fi
    resume_args=()
    log_mode="overwrite"
    if [[ -f "$destination/last.pt" ]]; then
      resume_args+=(--clean_resume)
      log_mode="append"
      echo "RESUME interrupted: task=$task method=$method"
    elif [[ -s "$destination/validation_history.jsonl" ]]; then
      echo "Refusing mixed state without last.pt: $destination" >&2
      exit 1
    else
      echo "START new: task=$task method=$method"
    fi
    command=(
      python -u main.py
      --gpu "$GPU" --feats 2 --action "$task"
      --multi_modality --seed 0
      --eval_protocol clean --clean_selection collapse_guarded_srcc
      --split_seed 0 --val_ratio 0.2
      --quality_aux_mode "$aux"
      --clean_output_dir "$destination"
      "${resume_args[@]}"
    )
    if [[ "$log_mode" == "append" ]]; then
      "${command[@]}" 2>&1 | tee -a "$destination/train.log"
    else
      "${command[@]}" 2>&1 | tee "$destination/train.log"
    fi
  done
  trace_root="$OUT/fairness_traces"
  mkdir -p "$trace_root/$task/seed_0"
  for method in "${METHODS[@]}"; do
    cp "$OUT/$task/$method/fairness_trace.json" \
      "$trace_root/$task/seed_0/$method.json"
  done
  python tools/compare_fairness_traces.py \
    --root "$trace_root" --task "$task" --seed 0 \
    --methods base coral unordered ordered \
    | tee "$OUT/$task/fairness_check.log"
done

python tools/summarize_clean_v2.py \
  --root "$OUT" --output_dir reports

echo "CLEAN V2 SEED-0 COMPLETE. READ reports/clean_v2_summary.md."
echo "DO NOT START CONTINUOUS OR SEEDS 1/2 AUTOMATICALLY."
