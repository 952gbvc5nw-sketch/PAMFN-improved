#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-5}"
OUT="${OUT:-results/continuous_score_anchor/seed0_screen}"
DECISION="${DECISION:-reports/clean_v2_decision.json}"
ACTIONS=(PCS Hoop Clubs)
METHODS=(current_unordered current_ordered unordered_continuous ordered_continuous)

[[ -f "$DECISION" ]] || {
  echo "Clean-v2 decision is missing: $DECISION" >&2
  exit 1
}
python - "$DECISION" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("conclusion") != "B" or not value.get("enter_continuous_anchor_screen"):
    raise SystemExit(
        "Continuous screen is not authorized by the Clean-v2 decision"
    )
PY

mkdir -p "$OUT"
for task in "${ACTIONS[@]}"; do
  for method in "${METHODS[@]}"; do
    case "$method" in
      current_unordered) aux="unordered_prototype" ;;
      current_ordered) aux="ordered_prototype" ;;
      unordered_continuous) aux="unordered_continuous" ;;
      ordered_continuous) aux="ordered_continuous" ;;
      *) echo "Unknown method: $method" >&2; exit 1 ;;
    esac
    destination="$OUT/$task/$method"
    mkdir -p "$destination"
    if [[ -f "$destination/final_test_metrics.json" ]]; then
      for artifact in \
          final_test_predictions.csv fairness_trace.json \
          best_validation_collapse_guarded_srcc.pt \
          best_validation_mse.pt last.pt validation_history.jsonl; do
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
    tee_args=()
    if [[ -f "$destination/last.pt" ]]; then
      resume_args+=(--clean_resume)
      tee_args+=(-a)
      echo "RESUME interrupted: task=$task method=$method"
    elif [[ -s "$destination/validation_history.jsonl" ]]; then
      echo "Refusing mixed state without last.pt: $destination" >&2
      exit 1
    else
      echo "START new: task=$task method=$method"
    fi
    python -u main.py \
      --gpu "$GPU" --feats 2 --action "$task" \
      --multi_modality --seed 0 \
      --eval_protocol clean --clean_selection collapse_guarded_srcc \
      --split_seed 0 --val_ratio 0.2 \
      --quality_aux_mode "$aux" \
      --clean_output_dir "$destination" \
      "${resume_args[@]}" \
      2>&1 | tee "${tee_args[@]}" "$destination/train.log"
  done
  trace_root="$OUT/fairness_traces"
  mkdir -p "$trace_root/$task/seed_0"
  for method in "${METHODS[@]}"; do
    cp "$OUT/$task/$method/fairness_trace.json" \
      "$trace_root/$task/seed_0/$method.json"
  done
  python tools/compare_fairness_traces.py \
    --root "$trace_root" --task "$task" --seed 0 \
    --methods "${METHODS[@]}" \
    | tee "$OUT/$task/fairness_check.log"
done

python tools/summarize_continuous_anchor.py \
  --root "$OUT" --output_dir reports

echo "CONTINUOUS ANCHOR SCREEN COMPLETE. STOP AFTER THE PRE-REGISTERED DECISION."
