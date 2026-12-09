"""Paths, the runs to evaluate and the fixed choices of the evaluation. See README.md."""

from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAJECTORY_DIR = REPO / "output" / "python" / "trajectory"
INPUT = TRAJECTORY_DIR / "input.anndata.zarr"
OUT_DIR = REPO / "output" / "python" / "evaluation"
STVCR_STATES_DIR = OUT_DIR / "stvcr_states"

# the 1,000 cells per timepoint drawn with seed 0 by python/data_processors/process_stereoseq_mouseembryo.py
SAMPLE_ID = "mosta_1000_per_timepoint_seed0"


@dataclass(frozen=True)
class Run:
  """A saved celltransition output under TRAJECTORY_DIR."""

  folder: str
  method: str
  config: str
  role: str  # "method" or "control"


# native mappings: the coupling each pipeline saved. Keyed by folder, because the moscot rerun
# still says method_id "moscot" in its uns.
RUNS = (
  Run("socs", "socs", "native", "method"),
  Run("moscot_eps0.01", "moscot", "native_eps0.01", "method"),
  Run("stvcr", "stvcr", "native", "method"),
  Run("stories", "stories", "native", "method"),
  Run("random_transition", "random_transition", "native", "control"),
)
EXCLUDED_RUNS = {
  "moscot": "the team default (epsilon=0.001) converged on none of the 7 intervals (costs went to "
  "-inf); evaluated with the converged epsilon=0.01 rerun in moscot_eps0.01 instead",
}

# the shared expression-only OT adapter, applied to the predicted states of these methods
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
