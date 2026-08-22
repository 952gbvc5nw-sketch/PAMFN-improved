#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU_ID="${GPU:-5}"
REFERENCE_ROOT="${REFERENCE_ROOT:-results/ordinal_prototype_seed0}"
OUT_ROOT="${OUT_ROOT:-results/quality_uncertainty_seed0}"
ACTIONS=(TES PCS Ball)

mkdir -p "$OUT_ROOT"
if [[ -e "$OUT_ROOT/uncertainty_summary.json" ]]; then
  echo "Refusing to overwrite completed screen: $OUT_ROOT" >&2
  exit 2
fi
python -m py_compile \
  tools/export_quality_uncertainty.py \
  tools/analyze_quality_uncertainty.py
python -m unittest tests.test_quality_uncertainty -v \
  2>&1 | tee "$OUT_ROOT/verification.log"
python tools/verify_ordinal_prototypes.py \
  2>&1 | tee -a "$OUT_ROOT/verification.log"

inputs=()
for action in "${ACTIONS[@]}"; do
  checkpoint="$REFERENCE_ROOT/$action/${action}_prototype_seed0.pth"
  output="$OUT_ROOT/${action}_uncertainty.csv"
  if [[ ! -s "$checkpoint" ]]; then
    echo "Missing Ordered Prototype checkpoint: $checkpoint" >&2
    exit 2
  fi
  echo "Exporting action=$action checkpoint=$checkpoint"
  python -u tools/export_quality_uncertainty.py \
    --gpu "$GPU_ID" \
    --action "$action" \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --seed 0 \
    2>&1 | tee "$OUT_ROOT/${action}_export.log"
  inputs+=("$output")
done

python tools/analyze_quality_uncertainty.py \
  --inputs "${inputs[@]}" \
  --output-dir "$OUT_ROOT" \
  --bootstrap 2000 \
  --seed 0 \
  2>&1 | tee "$OUT_ROOT/analysis.log"

echo "Quality uncertainty screen complete: $OUT_ROOT"
echo "Report: $OUT_ROOT/uncertainty_report.md"
