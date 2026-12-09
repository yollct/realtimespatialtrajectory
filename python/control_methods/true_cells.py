"""Positive control for extrapolation: the observed cells of the held-out timepoint, resampled
with replacement. Resampling keeps the score above zero, near the sampling noise of the cells.
Only control methods read the held-out cells."""

import numpy as np

from common import SPATIAL_KEY, cells_at, make_output  # noqa: F401
from task_common import neighbours_in_time, shared_expression

SUPPORTED = ("extrapolation",)


def extrapolation(adata, bm, t_holdout, n_pcs=20, seed=1):
  train_mask = ~np.isclose(adata.obs["time"].to_numpy(float), t_holdout)
  x, scale = shared_expression(adata, n_pcs, train_mask)
  held = cells_at(adata, t_holdout)
  idx = held[np.random.default_rng(seed).integers(len(held), size=len(held))]
  t_prev, t_next = neighbours_in_time(adata, t_holdout)
  prediction = {
    "X_pred": x[idx],
    "xy_pred": np.asarray(adata.obsm[SPATIAL_KEY], dtype=float)[idx],
    "source_obs": adata.obs_names[idx].to_numpy(dtype=str),
  }
  return prediction, {"n_pcs": n_pcs, "scale": scale, "t_holdout": t_holdout, "t_source": t_prev, "t_next": t_next}
