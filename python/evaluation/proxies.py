"""Descriptive diagnostics of a mapping: the spec's `_proxy` metrics.

None of these is accuracy: MOSTA has no independent ground truth of which cell descends from
which (see README.md). They describe how a mapping behaves: whether it keeps the relative layout
of the source cells, how much expression changes along it, which tissue labels it links.

Every function takes P, a dense row-normalised block (source cells x target cells, zero rows for
sources without mass), and works on the rows with mass only.
"""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import pearsonr, spearmanr


def barycentres(P, Y):
  """Expected target value of each source: (P @ Y) / row mass; NaN for rows without mass."""
  mass = P.sum(axis=1)
  has_mass = mass > 0
  out = np.full((P.shape[0], Y.shape[1]), np.nan)
  out[has_mass] = (P[has_mass] @ Y) / mass[has_mass, None]
  return out


def geometry_correlation(src_xy, bary_xy, max_pairs=500_000, seed=0):
  """Pearson and Spearman correlation of pairwise source distances with pairwise distances
  between the mapped barycentres. All pairs if there are at most max_pairs, else a seeded sample.

  Measures preservation of relative geometry, not migration accuracy. Invariant to rotation,
  reflection and translation of either frame."""
  n = len(src_xy)
  if n < 3:
    return {"pearson": None, "spearman": None, "n_pairs": 0, "reason": "fewer than 3 cells with mass"}
  if n * (n - 1) // 2 <= max_pairs:
    d_src, d_bary = pdist(src_xy), pdist(bary_xy)
  else:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
    keep = i != j
    d_src = np.linalg.norm(src_xy[i[keep]] - src_xy[j[keep]], axis=1)
    d_bary = np.linalg.norm(bary_xy[i[keep]] - bary_xy[j[keep]], axis=1)
  if np.ptp(d_src) == 0 or np.ptp(d_bary) == 0:
    return {"pearson": None, "spearman": None, "n_pairs": len(d_src), "reason": "constant distances"}
  return {
    "pearson": float(pearsonr(d_src, d_bary).statistic),
    "spearman": float(spearmanr(d_src, d_bary).statistic),
    "n_pairs": len(d_src),
    "reason": None,
  }


def knn_indices(X, k):
  """The k nearest other points of every point. Ties go to the lower index (stable sort)."""
  d = cdist(X, X)
  np.fill_diagonal(d, np.inf)
  return np.argsort(d, axis=1, kind="stable")[:, :k]


def knn_overlap(src_xy, bary_xy, k=15):
  """Mean share of each source's k nearest sources that are also among the k nearest of its
  barycentre. k = min(k, n - 1); None if fewer than 2 cells. A random map scores about k / (n - 1).

  Local coherence of the mapping, not recovery of true future neighbourhoods."""
  n = len(src_xy)
  if n < 2:
    return None, 0
  k = min(k, n - 1)
  a, b = knn_indices(src_xy, k), knn_indices(bary_xy, k)
  shared = [len(set(a[i].tolist()) & set(b[i].tolist())) for i in range(n)]
  return float(np.mean(shared) / k), k


def similarity_r2(src_xy, bary_xy):
  """R^2 of the best rotation + scale + translation from source positions to barycentres.

  The formula of python/metrics/celltransition.py (neighborhood_similarity): reflections are not
  allowed, so a mirrored map scores lower here than in geometry_correlation."""
  if len(src_xy) < 3:
    return None
  a = src_xy - src_xy.mean(axis=0)
  b = bary_xy - bary_xy.mean(axis=0)
  u, s, vt = np.linalg.svd(a.T @ b)
  d = np.sign(np.linalg.det(u @ vt))
  D = np.diag([1.0] * (a.shape[1] - 1) + [d])
  R = u @ D @ vt
  c = (s * np.diag(D)).sum() / (a**2).sum()
  resid = b - c * a @ R
  return float(1 - (resid**2).sum() / max((b**2).sum(), 1e-300))


def expression_change(P, q_src, q_tgt):
  """Squared expression distance along the mapping, sum_ij P_ij ||q_i - q_j||^2.

  mass_weighted: divided by the total mass (the spec's formula). source_equal: the mean over
  sources of their own conditional value. The two differ only when row masses differ (chained
  maps that lost mass). Transcriptional change: lower is not universally better."""
  mass = P.sum(axis=1)
  has_mass = mass > 0
  if not has_mass.any():
    return {"mass_weighted": None, "source_equal": None}
  per_row = (
    mass * (q_src**2).sum(axis=1)
    + P @ (q_tgt**2).sum(axis=1)
    - 2 * ((P @ q_tgt) * q_src).sum(axis=1)
  )
  per_row = np.maximum(per_row, 0.0)
  return {
    "mass_weighted": float(per_row[has_mass].sum() / mass[has_mass].sum()),
    "source_equal": float((per_row[has_mass] / mass[has_mass]).mean()),
  }


def domain_matrices(P, src_labels, tgt_labels):
  """Aggregate a mapping by tissue label.

  S[a, b]  mapping mass from the sources of label a to the targets of label b
  M[a, b]  S[a, b] / number of sources of label a: source-equal, over all sources of label a, so
           a row sums to the share of mass its sources keep (1 minus the lost share)
  Rows: the labels present among the sources; columns: those present among the targets."""
  src_labels, tgt_labels = np.asarray(src_labels, dtype=str), np.asarray(tgt_labels, dtype=str)
  rows, src_code = np.unique(src_labels, return_inverse=True)
  cols, tgt_code = np.unique(tgt_labels, return_inverse=True)
  A = np.zeros((len(src_labels), len(rows)))
  A[np.arange(len(src_labels)), src_code] = 1
  B = np.zeros((len(tgt_labels), len(cols)))
  B[np.arange(len(tgt_labels)), tgt_code] = 1
  S = A.T @ P @ B
  n_src = A.sum(axis=0)
  M = S / n_src[:, None]
  return S, M, rows, cols, n_src


def effective_number(weights):
  """exp(entropy) of a nonnegative vector, normalised to sum 1 (0 log 0 = 0); None if it sums to 0."""
  w = np.asarray(weights, dtype=float)
  total = w.sum()
  if total <= 0:
    return None
  p = w[w > 0] / total
  return float(np.exp(-(p * np.log(p)).sum()))


def domain_coherence(S):
  """Effective number of target labels per source label (forward, rows of S) and of source
  labels per target label (reverse, columns of S). Labels without mass get None.

  Organ-level coherence, not the spec's M13: the labels are not individual structures."""
  forward = [effective_number(row) for row in S]
  reverse = [effective_number(col) for col in S.T]
  return forward, reverse


def same_label_mass(P, src_labels, tgt_labels):
  """Mean share of a source's mass that lands on targets with its own label, over sources with mass.

  Describes label persistence only: differentiation and renamed labels (Lung primordium -> Lung)
  are expected, so a different label is not an error. Also returns how many of these sources
  carry a label that no target has."""
  src_labels, tgt_labels = np.asarray(src_labels, dtype=str), np.asarray(tgt_labels, dtype=str)
  mass = P.sum(axis=1)
  has_mass = mass > 0
  if not has_mass.any():
    return None, 0
  same = (P * (src_labels[:, None] == tgt_labels[None, :])).sum(axis=1)
  absent = int((~np.isin(src_labels[has_mass], tgt_labels)).sum())
  return float((same[has_mass] / mass[has_mass]).mean()), absent


def effective_targets(P):
  """Mean over rows with mass of exp(entropy) of the row: how many targets a source spreads over (DX01)."""
  mass = P.sum(axis=1)
  rows = P[mass > 0] / mass[mass > 0, None]
  if not len(rows):
    return None
  with np.errstate(divide="ignore", invalid="ignore"):
    entropy = -np.where(rows > 0, rows * np.log(rows), 0.0).sum(axis=1)
  return float(np.exp(entropy).mean())
