#!/bin/bash
# The recorded command sequence of the evaluation (see README.md). CPU only, about 6 minutes.
#
#   bash python/evaluation/run_all.sh
#
# Stops at the first failure. If the stVCR checks only warn (exit code 2), inspect
# output/python/evaluation/stvcr_states/stvcr_states_report.json, then run step 3 by hand with
# --accept_stvcr_warn.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
UV=${UV:-/lustre/groups/luckylab/code/shubham.chaudhary/projects/hackathon/envs/uv/bin/uv}
OUT=$REPO/output/python/evaluation
mkdir -p "$OUT/logs"
cd "$REPO"
export PYTHONNOUSERSITE=1 UV_LINK_MODE=copy OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
unset VIRTUAL_ENV

# 1. unit tests: the benchmark env (.venv) plus pytest and matplotlib as a uv overlay, which
#    leaves pyproject.toml, uv.lock and .venv untouched
"$UV" run --frozen --no-sync --with pytest --with matplotlib \
  python -m pytest -q -p no:cacheprovider python/evaluation/tests 2>&1 | tee "$OUT/logs/pytest.log"

# 2. stVCR's predicted states, from its saved model and rigid transformation; no training
CUDA_VISIBLE_DEVICES= tools/envs/stvcr/bin/python -B python/evaluation/recompute_stvcr_states.py 2>&1 \
  | tee "$OUT/logs/recompute_stvcr.log"

# 3. the evaluation: proxies on every mapping and horizon, tables, figures
"$UV" run --frozen --no-sync --with matplotlib python -B python/evaluation/run_evaluation.py 2>&1 \
  | tee "$OUT/logs/run_evaluation.log"
