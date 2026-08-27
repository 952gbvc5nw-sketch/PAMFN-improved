#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-2}"
FEAT_DIR="${FEAT_DIR:-./data/features}"
MANIFEST="${MANIFEST:-manifests/ordered_multiseed.yaml}"
REPORT_ROOT="${REPORT_ROOT:-reports/oq_stcm_v2}"

mkdir -p "$REPORT_ROOT"

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "OQ_STCM_V2_FORBIDDEN_TRACKED_DIRTY_WORKTREE" >&2
  git status --short --untracked-files=no >&2
  exit 2
fi

python -m py_compile \
  datasets.py \
  models/pamfn.py \
  tools/check_s3c_decomposition.py \
  tools/diagnose_s3c_temporal_quality.py \
  tests/test_oq_stcm_v2.py

python -m unittest tests.test_oq_stcm_v2 -v \
  2>&1 | tee "$REPORT_ROOT/unit_tests.log"

python tools/check_s3c_decomposition.py \
  --output "$REPORT_ROOT/stage3_decomposition_test.json" \
  2>&1 | tee "$REPORT_ROOT/stage3_decomposition_test.log"

CUDA_VISIBLE_DEVICES="$GPU" python \
  tools/diagnose_s3c_temporal_quality.py \
  --manifest "$MANIFEST" \
  --feat_dir "$FEAT_DIR" \
  --output_dir "$REPORT_ROOT" \
  --device cuda \
  2>&1 | tee "$REPORT_ROOT/source_diagnostic.log"

echo "OQ-STCM v2 Source Diagnostic finished."
cat "$REPORT_ROOT/source_gate.json"
