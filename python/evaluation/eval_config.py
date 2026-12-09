"""Paths, the mappings to evaluate and the fixed choices of the evaluation. See README.md."""

from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAJECTORY_DIR = REPO / "output" / "python" / "trajectory"
INPUT = TRAJECTORY_DIR / "input.anndata.zarr"
OUT_DIR = REPO / "output" / "python" / "evaluation"
STVCR_STATES_DIR = OUT_DIR / "stvcr_states"
STORIES_FGW_DIR = OUT_DIR / "stories_fgw"

# the 1,000 cells per timepoint drawn with seed 0 by python/data_processors/process_stereoseq_mouseembryo.py
SAMPLE_ID = "mosta_1000_per_timepoint_seed0"


@dataclass(frozen=True)
class Run:
  """A saved celltransition output: root / folder / celltransition.anndata.zarr."""

  root: Path
  folder: str
  method: str
  config: str
  role: str  # "method" or "control"
  group: str  # "main" or "supplementary"


# main: one mapping per method, the coupling each method's own procedure gives, plus the random control.
# The moscot rerun still says method_id "moscot" in its uns, so runs are keyed by folder.
RUNS = (
  Run(TRAJECTORY_DIR, "socs", "socs", "native", "method", "main"),
  Run(TRAJECTORY_DIR, "moscot_eps0.01", "moscot", "native_eps0.01", "method", "main"),
  Run(TRAJECTORY_DIR, "stvcr", "stvcr", "native", "method", "main"),
  Run(OUT_DIR, "stories_fgw", "stories", "fgw", "method", "main"),
  Run(TRAJECTORY_DIR, "random_transition", "random_transition", "native", "control", "main"),
  # supplementary ablations: never in the main tables, figures or the shared-bin definition
  Run(TRAJECTORY_DIR, "stories", "stories", "cellrank", "method", "supplementary"),
  Run(OUT_DIR, "stories_fgw_ode10", "stories", "fgw_ode10", "method", "supplementary"),
)
EXCLUDED_RUNS = {
  "moscot": "the team default (epsilon=0.001) converged on none of the 7 intervals (costs went to "
  "-inf); evaluated with the converged epsilon=0.01 rerun in moscot_eps0.01 instead",
}

# the expression-only OT adapter of v1, now a supplementary ablation
ADAPTER_METHODS = ("stories", "stvcr")
ADAPTER_ID = "expr_ot_emd_uniform"
ADAPTER_CONFIG = "adapter"
NO_ADAPTER = "none"

# expression spaces: X_pca has 50 PCs (fit on 2,000 HVGs of all 8,000 cells); the methods with
# predicted states use the first 20 PCs divided by their largest absolute value
N_SHARED_PCS = 20
STORED_SHARED_SCALE = 32.15812301635742  # uns of the stories and stvcr outputs

# proxies
KNN_K = 15
MAX_PAIRS = 500_000  # all pairs when n(n-1)/2 is at most this (always, with 1,000 cells)
PAIR_SEED = 0
