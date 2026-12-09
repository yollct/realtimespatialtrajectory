"""Helpers shared by the trajectory methods (socs.py, stories.py, stvcr.py) and their controls.

A method module defines one function per task it supports, listed in SUPPORTED:

  celltransition(adata, bm, ...) -> (out, coupling, t_next)
      out       AnnData from make_output, one row per input cell
      coupling  cells x cells sparse matrix: row i spreads cell i over its predicted
                descendants at the next timepoint, and sums to 1 (or 0 if it has none)
      t_next    the next timepoint of every cell (NaN at the last timepoint)

  extrapolation(adata, bm, t_holdout, ...) -> (prediction, meta)
      prediction  {"X_pred": predicted cells x n_pcs, in the space of task_common.shared_expression,
                   "xy_pred": positions (optional), "weights": cell weights (optional),
                   "source_obs": the observed cell each prediction comes from}
      meta        dict, must hold n_pcs and scale

`bm` (Bench) times the phases of a method. python/run_task.py calls these functions and
writes their results; it needs only numpy, scipy, pandas and anndata, so that it runs in the
environment of every method.
"""

import contextlib
import json
import resource
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

TIME_KEY = "time"
SPATIAL_KEY = "spatial"
PCA_KEY = "X_pca"
LABEL_KEY = "label"


def times_of(adata):
  return adata.obs[TIME_KEY].to_numpy(dtype=float)


def cells_at(adata, t):
  """Integer indices of the cells observed at time t."""
  return np.flatnonzero(np.isclose(times_of(adata), t))


def consecutive_pairs(adata):
  """(t0, t1) for every pair of consecutive observed timepoints."""
  times = sorted(float(t) for t in np.unique(times_of(adata)))
  return list(zip(times[:-1], times[1:]))


def topk_rows(matrix, k):
  """Keep the k largest entries of every row, renormalized to sum to 1.

  Returns the sparse block and, per row, the share of its mass that was kept."""
  matrix = np.asarray(matrix, dtype=np.float64)
  n_rows, n_cols = matrix.shape
  k = min(k, n_cols)
  top = np.argpartition(-matrix, k - 1, axis=1)[:, :k]
  vals = np.take_along_axis(matrix, top, axis=1)
  total = matrix.sum(axis=1)
  kept_mass = vals.sum(axis=1)
  kept = np.divide(kept_mass, total, out=np.zeros_like(total), where=total > 0)
  vals = np.divide(vals, kept_mass[:, None], out=np.zeros_like(vals), where=kept_mass[:, None] > 0)
  block = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n_rows), k), top.ravel())), shape=(n_rows, n_cols))
  block.eliminate_zeros()
  return block, kept


def knn_rows(query, reference, k):
  """Spread every query point evenly over its k nearest reference points."""
  k = min(k, len(reference))
  _, nearest = cKDTree(np.asarray(reference)).query(np.asarray(query), k=k)
  nearest = np.asarray(nearest).reshape(len(query), k)
  return sp.csr_matrix(
    (np.full(nearest.size, 1.0 / k), (np.repeat(np.arange(len(query)), k), nearest.ravel())),
    shape=(len(query), len(reference)),
  )


class CouplingBuilder:
  """Assemble the per-pair blocks into one cells x cells matrix."""

  def __init__(self, adata):
    self.n = adata.n_obs
    self.t_next = np.full(self.n, np.nan)
    self.rows, self.cols, self.vals = [], [], []

  def add(self, src, tgt, block, t1):
    block = sp.coo_matrix(block)
    self.rows.append(np.asarray(src)[block.row])
    self.cols.append(np.asarray(tgt)[block.col])
    self.vals.append(block.data)
    self.t_next[src] = t1

  def build(self):
    if not self.vals:
      return sp.csr_matrix((self.n, self.n), dtype=np.float32)
    coupling = sp.csr_matrix(
      (np.concatenate(self.vals).astype(np.float32), (np.concatenate(self.rows), np.concatenate(self.cols))),
      shape=(self.n, self.n),
    )
    coupling.eliminate_zeros()
    return coupling


def make_output(adata, method_id):
  """An empty output with the cells of the input and the ids of the dataset and method."""
  out = ad.AnnData(obs=pd.DataFrame(index=pd.Index(adata.obs_names.astype(str), dtype=object)))
  out.uns["dataset_id"] = str(adata.uns.get("dataset_id", "unknown"))
  out.uns["normalization_id"] = str(adata.uns.get("normalization_id", "unknown"))
  out.uns["method_id"] = method_id
  return out


def finish_output(out, coupling, t_next):
  out.obsp["coupling"] = sp.csr_matrix(coupling)
  out.obs["t_next"] = np.asarray(t_next, dtype=float)
  return out


def jsonable_uns(out):
  """Store nested dicts of uns as JSON strings, which every anndata version can write."""
  for key, value in list(out.uns.items()):
    if isinstance(value, dict):
      out.uns[key] = json.dumps(value, default=str)


def _peak_rss_gb():
  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # bytes on macOS, kB on Linux


class Bench:
  """Wall time and peak memory of the phases of a method, plus whatever it records."""

  def __init__(self):
    self.start = time.perf_counter()
    self.values = {}

  @contextlib.contextmanager
  def phase(self, name):
    t0 = time.perf_counter()
    print(f"[bench] {name} ...", flush=True)
    yield
    self.values[f"{name}_s"] = round(time.perf_counter() - t0, 2)
    print(f"[bench] {name} took {self.values[f'{name}_s']} s", flush=True)

  def record(self, **values):
    self.values.update(values)

  def summary(self):
    return {**self.values, "total_s": round(time.perf_counter() - self.start, 2), "peak_rss_gb": round(_peak_rss_gb(), 3)}
