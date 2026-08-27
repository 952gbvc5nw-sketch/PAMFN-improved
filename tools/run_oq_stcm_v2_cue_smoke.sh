#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

GPU="${GPU:-2}"
FEAT_DIR="${FEAT_DIR:-./data/features}"
RESULT_ROOT="${RESULT_ROOT:-results/oq_stcm_v2_cue_smoke}"
REPORT_ROOT="${REPORT_ROOT:-reports/oq_stcm_v2_cue_smoke}"
SOURCE_GATE="${SOURCE_GATE:-reports/oq_stcm_v2_normwise_v2/source_gate.json}"

mkdir -p "$RESULT_ROOT" "$REPORT_ROOT"

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "OQ_STCM_CUE_SMOKE_FORBIDDEN_TRACKED_DIRTY_WORKTREE" >&2
  git status --short --untracked-files=no >&2
  exit 2
fi

python - "$SOURCE_GATE" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"OQ_STCM_SOURCE_GATE_MISSING: {path}")
gate = json.loads(path.read_text(encoding="utf-8"))
if gate.get("decision") != "S3C_TEMPORAL_QUALITY_SOURCE_PASS":
    raise SystemExit("OQ_STCM_SOURCE_GATE_NOT_PASSED")
print("OQ_STCM_SOURCE_GATE_CONFIRMED")
PY

python -m py_compile \
  main.py \
  pipeline.py \
  models/pamfn.py \
  models/temporal_cue.py \
  tests/test_oq_stcm_v2.py \
  tests/test_oq_stcm_cue.py \
  tools/smoke_oq_stcm_cue.py

python -m unittest \
  tests.test_oq_stcm_v2 \
  tests.test_oq_stcm_cue -v \
  2>&1 | tee "$REPORT_ROOT/unit_tests.log"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  tools/smoke_oq_stcm_cue.py \
  --feat_dir "$FEAT_DIR" \
  --output_dir "$RESULT_ROOT" \
  --report_dir "$REPORT_ROOT" \
  2>&1 | tee "$REPORT_ROOT/cue_smoke.log"

cat "$REPORT_ROOT/cue_smoke_gate.json"
