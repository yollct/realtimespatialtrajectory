"""The shared expression-only OT adapter, for the methods that predict states (STORIES, stVCR).

Both methods move every cell of time t forward to time t+1 in the same expression space (the
first 20 PCs divided by their largest absolute value). The adapter matches these predicted
states to the cells observed at t+1, the same way for both methods:

  cost        squared Euclidean distance between predicted and observed states, divided by its max
  marginals   uniform and balanced (growth weights are kept apart, not used)
  solver      exact optimal transport (POT ot.emd), no regularisation
  inputs      expression only: no labels, no positions, no growth weights
"""

import time

import numpy as np
import ot

from couplings import blocks_from_dense, cells_at, time_pairs


def expression_ot(y_pred, x_target):
  """Exact OT from predicted states (rows) to observed target cells (columns).

  Returns the raw plan T (each row sums to 1/n_source) and a record of the choices made."""
  y_pred = np.asarray(y_pred, dtype=np.float64)
  x_target = np.asarray(x_target, dtype=np.float64)
  if not (np.isfinite(y_pred).all() and np.isfinite(x_target).all()):
    raise ValueError("predicted or observed states contain NaN or inf")
  cost = ot.dist(y_pred, x_target, metric="sqeuclidean")
  cost_max = float(cost.max())
  a = np.full(len(y_pred), 1.0 / len(y_pred))
  b = np.full(len(x_target), 1.0 / len(x_target))
  T, log = ot.emd(a, b, cost / cost_max, numItermax=10_000_000, log=True)
  info = {
    "cost": "squared Euclidean / max",
    "cost_max": cost_max,
    "cost_median": float(np.median(cost)),
    "transport_cost": float((T * cost).sum()),
    "regularisation": "none (exact ot.emd)",
    "marginals": "uniform, balanced",
    "labels_used": False,
    "positions_used": False,
    "growth_weights_used": False,
    "result_code": int(log["result_code"]),
    "warning": log.get("warning"),
  }
  return T, info


def adapter_blocks(states, x_observed, times):
  """Adapter Blocks for every pair of consecutive times, and one record per block.

  states: predicted state of every cell at the next time (rows of the last time are unused)."""
  T_blocks, srcs, tgts, records = [], [], [], []
  pairs = time_pairs(times)
  for t0, t1 in pairs:
    src, tgt = cells_at(times, t0), cells_at(times, t1)
    start = time.perf_counter()
    T, info = expression_ot(states[src], x_observed[tgt])
    info.update(t0=t0, t1=t1, n_source=len(src), n_target=len(tgt), seconds=round(time.perf_counter() - start, 3))
    if info["result_code"] != 1:
      raise RuntimeError(f"ot.emd did not solve {t0:g}->{t1:g}: {info}")
    T_blocks.append(T)
    srcs.append(src)
    tgts.append(tgt)
    records.append(info)
  return blocks_from_dense(T_blocks, srcs, tgts, pairs), records


def load_stvcr_states(npz_path, obs_names):
  """Predicted states and growth weights saved by recompute_stvcr_states.py."""
  saved = np.load(npz_path, allow_pickle=False)
  if list(saved["obs_names"]) != list(map(str, obs_names)):
    raise ValueError(f"{npz_path} does not have the cells of the input, in the same order")
  return saved["x_pred_shared"], saved["growth"]
