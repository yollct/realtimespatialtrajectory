"""Mappings as blocks between consecutive timepoints: validation, row normalisation, chaining.

A saved coupling is one cells x cells matrix in the order of the input cells; its only nonzero
entries map the cells of a timepoint onto those of the next one. Here it is cut into one dense
block per pair of consecutive timepoints, source cells as rows and target cells as columns.

P is the row-normalised block: P[i, j] = T[i, j] / sum_j T[i, j]. A row without mass stays zero,
never uniform. Chaining multiplies blocks and never renormalises, so mass lost on the way stays
lost (a source whose descendants have no descendants keeps a zero row).

Runs in Python 3.11 with numpy 1.26 too (recompute_stvcr_states.py imports it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Block:
  """A mapping from the cells of time t0 to those of time t1 over n_steps intervals."""

  src: np.ndarray  # positions of the source cells in the input (the rows of P)
  tgt: np.ndarray  # positions of the target cells (the columns of P)
  t0: float
  t1: float
  n_steps: int
  P: np.ndarray  # dense, row-normalised; rows without mass are zero
  T: np.ndarray | None = None  # the raw block, for adjacent intervals

  @property
  def row_mass(self):
    return self.P.sum(axis=1)


def time_pairs(times):
  """(t0, t1) for every pair of consecutive observed times."""
  unique = np.unique(np.asarray(times, dtype=float))
  return [(float(a), float(b)) for a, b in zip(unique[:-1], unique[1:])]


def cells_at(times, t):
  return np.flatnonzero(np.isclose(np.asarray(times, dtype=float), t))


def row_normalise(T):
  """P with rows summing to 1 where T has mass, and zero rows elsewhere; and the row masses."""
  T = np.asarray(T, dtype=np.float64)
  mass = T.sum(axis=1)
  P = np.zeros_like(T)
  has_mass = mass > 0
  P[has_mass] = T[has_mass] / mass[has_mass, None]
  return P, mass


def validate_coupling(coupling, obs_names, ref_obs_names, times, t_next=None):
  """Check a saved cells x cells coupling against the input. Returns {"ok", "checks", "errors"}."""
  coupling = sp.csr_matrix(coupling)
  times = np.asarray(times, dtype=float)
  n = len(ref_obs_names)
  checks = {
    "shape": coupling.shape == (n, n),
    "same_cells_same_order": list(map(str, obs_names)) == list(map(str, ref_obs_names)),
    "finite": bool(np.isfinite(coupling.data).all()),
    "nonnegative": bool((coupling.data >= 0).all()),
  }
  if checks["shape"]:
    # every nonzero maps a cell to a cell of the next observed time
    unique = np.unique(times)
    next_of = {float(a): float(b) for a, b in zip(unique[:-1], unique[1:])}
    expected = np.array([next_of.get(float(t), np.nan) for t in times])
    coo = coupling.tocoo()
    checks["next_timepoint_only"] = bool(np.isclose(times[coo.col], expected[coo.row]).all())
    last = np.isclose(times, unique[-1])
    checks["last_timepoint_rows_empty"] = bool(coupling[np.flatnonzero(last)].nnz == 0)
    if t_next is not None:
      t_next = np.asarray(t_next, dtype=float)
      ok_next = np.where(np.isnan(expected), np.isnan(t_next), np.isclose(t_next, expected))
      checks["t_next_consistent"] = bool(ok_next.all())
  errors = [name for name, ok in checks.items() if not ok]
  return {"ok": not errors, "checks": {k: bool(v) for k, v in checks.items()}, "errors": errors}


def adjacent_blocks(coupling, times):
  """One Block per pair of consecutive times, with the raw block T and row-normalised P."""
  coupling = sp.csr_matrix(coupling, dtype=np.float64)
  blocks = []
  for t0, t1 in time_pairs(times):
    src, tgt = cells_at(times, t0), cells_at(times, t1)
    T = coupling[src][:, tgt].toarray()
    P, _ = row_normalise(T)
    blocks.append(Block(src, tgt, t0, t1, 1, P, T))
  return blocks


def blocks_from_dense(T_blocks, src_list, tgt_list, pairs):
  """Blocks from raw dense blocks (e.g. the adapter's transport plans)."""
  blocks = []
  for T, src, tgt, (t0, t1) in zip(T_blocks, src_list, tgt_list, pairs):
    P, _ = row_normalise(T)
    blocks.append(Block(np.asarray(src), np.asarray(tgt), t0, t1, 1, P, np.asarray(T, dtype=np.float64)))
  return blocks


def chain(a, b):
  """The map a then b: P = P_a @ P_b, after aligning the targets of a with the sources of b.

  No renormalisation: rows whose mass is lost on the way keep less mass, or none."""
  if len(a.tgt) != len(b.src) or set(a.tgt.tolist()) != set(b.src.tolist()):
    raise ValueError(f"cannot chain {a.t0:g}->{a.t1:g} with {b.t0:g}->{b.t1:g}: intermediate cells differ")
  position = {cell: k for k, cell in enumerate(b.src.tolist())}
  order = np.array([position[cell] for cell in a.tgt.tolist()])
  return Block(a.src, b.tgt, a.t0, b.t1, a.n_steps + b.n_steps, a.P @ b.P[order])


def horizon_levels(blocks):
  """Yield (h, maps) for h = 1..len(blocks), where maps[s] goes from blocks[s].t0 over h intervals.

  Only one horizon is held at a time: each level is the previous one chained with one more block."""
  current = list(blocks)
  for h in range(1, len(blocks) + 1):
    yield h, current
    current = [chain(current[s], blocks[s + h]) for s in range(len(current) - 1)]


def horizons(blocks):
  """Yield (start, h, block) for every start interval and every horizon h = 1..len(blocks).

  With 7 adjacent blocks that is 7 + 6 + ... + 1 = 28 maps."""
  for h, maps in horizon_levels(blocks):
    for start, block in enumerate(maps):
      yield start, h, block


def compare_couplings(saved, recomputed, times):
  """Per pair of consecutive times: nonzeros, share of rows with the same support, max abs difference."""
  saved = sp.csr_matrix(saved, dtype=np.float64)
  recomputed = sp.csr_matrix(recomputed, dtype=np.float64)
  result = {}
  for t0, t1 in time_pairs(times):
    src, tgt = cells_at(times, t0), cells_at(times, t1)
    a, b = saved[src][:, tgt].toarray(), recomputed[src][:, tgt].toarray()
    same_support = ((a > 0) == (b > 0)).all(axis=1)
    result[f"{t0:g}->{t1:g}"] = {
      "nnz_saved": int((a > 0).sum()),
      "nnz_recomputed": int((b > 0).sum()),
      "rows_identical_support": float(same_support.mean()),
      "max_abs_diff": float(np.abs(a - b).max()),
    }
  return result
