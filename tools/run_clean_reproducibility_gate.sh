#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-5}"
EPOCHS="${EPOCHS:-2}"
OUT="${OUT:-results/clean_reproducibility_gate}"
METHODS=(base coral unordered ordered)

run_clean() {
  local task="$1" method="$2" suffix="$3"
  local aux="none"
  [[ "$method" == coral ]] && aux="coral"
  [[ "$method" == unordered ]] && aux="unordered_prototype"
  [[ "$method" == ordered ]] && aux="ordered_prototype"
  local destination="$OUT/$task/${method}_${suffix}"
  mkdir -p "$destination"
  python -u main.py \
    --gpu "$GPU" --feats 2 --action "$task" \
    --multi_modality --seed 0 --epochs "$EPOCHS" \
    --eval_protocol clean --split_seed 0 --val_ratio 0.2 \
    --quality_aux_mode "$aux" \
    --clean_output_dir "$destination" \
    2>&1 | tee "$destination/train.log"
  cp "fairness_traces/$task/seed_0/$method.json" \
    "$destination/fairness_trace.json"
}

python -m unittest discover -s tests -v

# Same-seed double runs. Any comparison failure stops this script.
for specification in "PCS ordered" "Ball coral" "Hoop base"; do
  read -r task method <<< "$specification"
  run_clean "$task" "$method" run1
  run_clean "$task" "$method" run2
  python tools/compare_reproducibility_runs.py \
    --run-a "$OUT/$task/${method}_run1" \
    --run-b "$OUT/$task/${method}_run2" \
    --atol 1e-7 \
    > "$OUT/$task/${method}_reproducibility.json"
done

# Cross-method fairness gate on Ball.
for method in "${METHODS[@]}"; do
  run_clean Ball "$method" fairness
done
python tools/compare_fairness_traces.py \
  --task Ball --seed 0 \
  --methods base coral unordered ordered \
  | tee "$OUT/Ball/fairness_check.log"

echo "REPRODUCIBILITY AND FAIRNESS GATES PASSED"

