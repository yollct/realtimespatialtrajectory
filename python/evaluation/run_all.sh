#!/bin/bash
# The recorded command sequence of the evaluation (v2, see README.md). CPU only, about 30 minutes.
#
#   bash python/evaluation/run_all.sh
#
# Stops at the first failure. Steps 2 and 4 exit with code 2 when their checks only warn: inspect
# the report they name, then run the later steps by hand (run_evaluation.py takes --accept_stvcr_warn).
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

# 2. STORIES: restore the saved potential (read-only, from a copy), push every day one Euler step,
#    match by the paper's FGW; also every longer push for the direct predictions. No training.
#    Report: stories_fgw/stories_fgw_report.json
tools/envs/stories/bin/python -B python/evaluation/stories_fgw_coupling.py --self_test --device cpu 2>&1 \
  | tee "$OUT/logs/stories_fgw_self_test.log"
tools/envs/stories/bin/python -B python/evaluation/stories_fgw_coupling.py --device cpu 2>&1 \
  | tee "$OUT/logs/stories_fgw.log"

# 3. independent checks of the STORIES plans (float64 objective, POT's FGW, ordering)
"$UV" run --frozen --no-sync python -B python/evaluation/verify_stories_fgw.py 2>&1 \
  | tee "$OUT/logs/verify_stories_fgw.log"

# 4. stVCR's predicted states from its saved models and rigid transformations, no training; with
#    --direct also every longer push and the rebuilt held-out forecast. Report: stvcr_states/
CUDA_VISIBLE_DEVICES= tools/envs/stvcr/bin/python -B python/evaluation/recompute_stvcr_states.py --direct 2>&1 \
  | tee "$OUT/logs/recompute_stvcr_states.log"

# 5. the coupling evaluation: proxies on every mapping and horizon, main and supplementary tables, figures
"$UV" run --frozen --no-sync --with matplotlib python -B python/evaluation/run_evaluation.py 2>&1 \
  | tee "$OUT/logs/run_evaluation.log"

# 6. the direct predictions of STORIES and stVCR (W2, MMD), reconstruction and held-out forecast
"$UV" run --frozen --no-sync --with matplotlib python -B python/evaluation/run_direct_predictions.py 2>&1 \
  | tee "$OUT/logs/run_direct_predictions.log"
