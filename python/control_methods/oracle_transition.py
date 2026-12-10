"""Positive control for celltransition: a map built from what the metrics check against.

There is no ground-truth lineage, so the best achievable map is unknown. This control uses
the information no tool gets: the labels, the label mapping and the positions. For every pair
of consecutive days:

  1. align the two sections: centre and scale each, then fit a rotation (reflection allowed),
     scale and translation, first on the centroids of the labels both days share, then
     refined by matching each cell to its nearest allowed-label cell (a few rounds);
  2. map each cell evenly onto its k nearest next-day cells in the aligned positions:
       mode="label"    among the cells whose label it may become (the same label, or an
                       allowed descendant of the label mapping; all cells if the next day has
                       none): the positive control of mapped accuracy (oracle_label)
       mode="spatial"  among all next-day cells: the positive control of neighborhood
                       similarity and spatial descendant distance (oracle_spatial)

Labels, layout and expression pull in different directions, so one map cannot be best on all
metrics: each mode is the positive control of the metrics it targets. Expression is not used,
so neither is a reference for descendant distance in PCA or pseudotime: there, each map's own
_lower bound is the reference. k=2 matches random_transition, so the controls bracket the
tools with the same number of descendants.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from common import LABEL_KEY, SPATIAL_KEY, CouplingBuilder, cells_at, consecutive_pairs, make_output

SUPPORTED = ("celltransition",)


def _allowed(label_mapping):
  """{ancestor: set of allowed descendant labels} from the mapping CSV (or empty)."""
  if not label_mapping:
    return {}
  m = pd.read_csv(label_mapping, comment="#", dtype=str, skipinitialspace=True)
  if "status" not in m:
    m["status"] = "allowed"
  m = m.fillna({"status": "allowed"}).apply(lambda c: c.str.strip())
  m = m[m["status"].str.lower() == "allowed"]
  return m.groupby("ancestor")["descendant"].apply(set).to_dict()


def _normalise(xy):
  xy = xy - xy.mean(axis=0)
  return xy / np.sqrt((xy**2).sum(axis=1).mean())


def _similarity(a, b, w=None):
  """Rotation (reflection allowed), scale and translation taking a onto b (weighted)."""
  w = np.ones(len(a)) if w is None else np.asarray(w, float)
  w = w / w.sum()
  ma, mb = w @ a, w @ b
  a0, b0 = a - ma, b - mb
  u, s, vt = np.linalg.svd((a0 * w[:, None]).T @ b0)
  d = np.ones(len(s))
  d[-1] = np.sign(np.linalg.det(u @ vt))  # proper rotation, as the metric fits
  r = u @ np.diag(d) @ vt
  c = (s * d).sum() / max((w * (a0**2).sum(axis=1)).sum(), 1e-300)
  return lambda x: c * (x - ma) @ r + mb


def celltransition(adata, bm, label_mapping=None, mode="label", k=2, n_iter=5):
  if mode not in ("label", "spatial"):
    raise ValueError(f"mode must be label or spatial, not {mode!r}")
  allowed = _allowed(label_mapping)
  labels = adata.obs[LABEL_KEY].astype(str).to_numpy()
  xy_all = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float64)
  builder = CouplingBuilder(adata)
  for t0, t1 in consecutive_pairs(adata):
    src, tgt = cells_at(adata, t0), cells_at(adata, t1)
    a, b = _normalise(xy_all[src]), _normalise(xy_all[tgt])
    la, lb = labels[src], labels[tgt]
    ok_label = {l: ({l} | allowed.get(l, set())) & set(lb) for l in np.unique(la)}
    # candidates per source label: allowed-label cells of the next day, or all of them
    cand = {l: np.flatnonzero(np.isin(lb, list(s))) if s else np.arange(len(tgt)) for l, s in ok_label.items()}
    # 1. coarse alignment on the centroids of the labels both days share
    shared = sorted(set(la) & set(lb))
    if len(shared) >= 3:
      ca = np.array([a[la == l].mean(axis=0) for l in shared])
      cb = np.array([b[lb == l].mean(axis=0) for l in shared])
      w = [min((la == l).sum(), (lb == l).sum()) for l in shared]
      fit = _similarity(ca, cb, w)
      aligned = fit(a)
    else:
      aligned = a
    # 2. refine: match each cell to its nearest allowed-label cell, refit
    trees = {l: cKDTree(b[c]) for l, c in cand.items()}
    for _ in range(n_iter):
      match = np.empty(len(src), dtype=int)
      for l, c in cand.items():
        rows = np.flatnonzero(la == l)
        match[rows] = c[trees[l].query(aligned[rows], k=1)[1]]
      aligned = _similarity(a, b[match])(a)
    # 3. k nearest cells in the aligned positions, evenly weighted: any cell (spatial), or
    #    allowed-label cells (label)
    if mode == "spatial":
      kk = min(k, len(tgt))
      nn = np.asarray(cKDTree(b).query(aligned, k=kk)[1]).reshape(len(src), kk)
      block = sp.csr_matrix((np.full(nn.size, 1.0 / kk), (np.repeat(np.arange(len(src)), kk), nn.ravel())),
                            shape=(len(src), len(tgt)))
      builder.add(src, tgt, block, t1)
      continue
    r_idx, c_idx = [], []
    for l, c in cand.items():
      rows = np.flatnonzero(la == l)
      kk = min(k, len(c))
      nn = np.asarray(trees[l].query(aligned[rows], k=kk)[1]).reshape(len(rows), kk)
      r_idx.append(np.repeat(rows, kk))
      c_idx.append(c[nn].ravel())
    r_idx, c_idx = np.concatenate(r_idx), np.concatenate(c_idx)
    weights = 1.0 / np.bincount(r_idx, minlength=len(src))[r_idx]
    block = sp.csr_matrix((weights, (r_idx, c_idx)), shape=(len(src), len(tgt)))
    builder.add(src, tgt, block, t1)
  return make_output(adata, "oracle_transition"), builder.build(), builder.t_next
