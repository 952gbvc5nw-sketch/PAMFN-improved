#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

export GPU_LIST="${GPU_LIST:-0 1 2}"
export SEEDS="${SEEDS:-42 3407}"
export ROOT="${ROOT:-results/cmsr_historical_extra_seeds_42_3407}"
export REPORT_ROOT="${REPORT_ROOT:-reports/cmsr_historical_extra_seeds_42_3407}"
export SMOKE_ROOT="${SMOKE_ROOT:-results/cmsr_historical_smoke}"
export HISTORICAL_PRETRAIN_ROOT="${HISTORICAL_PRETRAIN_ROOT:-results/cmsr_mechanism_seed0}"
export RESUME="${RESUME:-1}"

echo "CMSR extra seeds: $SEEDS"
echo "CMSR GPUs: $GPU_LIST"
echo "CMSR result root: $ROOT"
echo "CMSR report root: $REPORT_ROOT"

exec bash tools/run_cmsr_historical_revalidation.sh
