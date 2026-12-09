"""Helpers for the extrapolation task, shared by the methods and the metric."""

import numpy as np

from common import PCA_KEY, times_of


def shared_expression(adata, n_pcs, train_mask):
  """The first n_pcs PCs, divided by their largest absolute value over the training cells.

  Every method gets the same expression space, and the metric scores the predictions in it."""
  x = np.asarray(adata.obsm[PCA_KEY][:, :n_pcs], dtype=np.float64)
  scale = float(np.abs(x[np.asarray(train_mask)]).max())
  return x / scale, scale


def neighbours_in_time(adata, t_holdout):
  """The observed timepoints just before and just after t_holdout (None if there is none after)."""
  times = np.unique(times_of(adata))
  before = times[times < t_holdout - 1e-9]
  after = times[times > t_holdout + 1e-9]
  if len(before) == 0:
    raise SystemExit(f"No timepoint before {t_holdout}: cannot predict it")
  return float(before.max()), (float(after.min()) if len(after) else None)
