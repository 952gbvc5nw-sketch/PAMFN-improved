#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-5}"
CLEAN_V1_ROOT="${CLEAN_V1_ROOT:-results/clean_seed0_formal_v3}"
export CUDA_VISIBLE_DEVICES="$GPU"

python -u tools/diagnose_clean_checkpoints.py \
  --clean_v1_root "$CLEAN_V1_ROOT" \
  --tasks PCS Ball Hoop \
  --methods base coral unordered ordered \
  --output_csv reports/posthoc_checkpoint_diagnostic.csv \
  --report reports/checkpoint_selection_diagnosis.md \
  --cache_dir reports/posthoc_checkpoint_details

echo "POST-HOC CHECKPOINT DIAGNOSTIC COMPLETE. RESULTS ARE DIAGNOSTIC ONLY."
