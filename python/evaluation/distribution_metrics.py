"""Distances between a predicted and an observed set of expression states (direct predictions).

Used for the states STORIES and stVCR push forward, before any matching: they say how close the predicted
population is to the observed one, not which bin becomes which.
"""

import numpy as np
import ot
from scipy.spatial.distance import cdist, pdist

MMD_SCALES = (0.5, 1.0, 2.0)  # bandwidths, in multiples of the global sigma
N_SPLITS = 10
SPLIT_SEED = 0


def _weights(w, n):
  if w is None:
    return np.full(n, 1.0 / n)
  w = np.asarray(w, dtype=np.float64)
  return w / w.sum()


def w2(X, Y, a=None, b=None):
  """2-Wasserstein distance: sqrt of exact OT (ot.emd2) with squared Euclidean cost."""
  a, b = _weights(a, len(X)), _weights(b, len(Y))
  cost = ot.dist(np.asarray(X, np.float64), np.asarray(Y, np.float64))
  return float(np.sqrt(max(ot.emd2(a, b, cost, numItermax=10_000_000), 0.0)))


def rms_spread(Y):
  """sqrt(mean ||y - mean y||^2): the scale python/metrics/extrapolation.py divides W2 by."""
  Y = np.asarray(Y, np.float64)
  return float(np.sqrt(((Y - Y.mean(axis=0)) ** 2).sum(axis=1).mean()))


def global_sigma(Z, max_points=4000, seed=0):
  """Median pairwise Euclidean distance of Z (a seeded sample of max_points if larger)."""
  Z = np.asarray(Z, np.float64)
  if len(Z) > max_points:
    Z = Z[np.random.default_rng(seed).choice(len(Z), max_points, replace=False)]
  return float(np.median(pdist(Z)))


def _kernel(A, B, sigma, scales):
  d2 = cdist(A, B, "sqeuclidean")
  return np.mean([np.exp(-d2 / (2 * (c * sigma) ** 2)) for c in scales], axis=0)


def mmd2(X, Y, sigma, a=None, b=None, scales=MMD_SCALES):
  """Unbiased squared MMD with weights, kernel = mean of Gaussian kernels at bandwidths scales * sigma.

  sum_{i!=i'} a_i a_i' k(x_i, x_i') / (1 - sum a^2) + the same for y - 2 sum_ij a_i b_j k(x_i, y_j).
  With uniform weights this is the usual U-statistic; it can be slightly negative when the sets match."""
  X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
  a, b = _weights(a, len(X)), _weights(b, len(Y))
  Kxx, Kyy, Kxy = _kernel(X, X, sigma, scales), _kernel(Y, Y, sigma, scales), _kernel(X, Y, sigma, scales)
  xx = (a @ Kxx @ a - (a**2 * np.diag(Kxx)).sum()) / (1 - (a**2).sum())
  yy = (b @ Kyy @ b - (b**2 * np.diag(Kyy)).sum()) / (1 - (b**2).sum())
  return float(xx + yy - 2 * a @ Kxy @ b)


def ess(w):
  """Effective sample size (sum w)^2 / sum w^2."""
  w = np.asarray(w, np.float64)
  return float(w.sum() ** 2 / (w**2).sum())


def splits(n, n_splits=N_SPLITS, seed=SPLIT_SEED):
  """n_splits seeded random halves (A, B) of range(n)."""
  rng = np.random.default_rng(seed)
  out = []
  for _ in range(n_splits):
    perm = rng.permutation(n)
    out.append((perm[: n // 2], perm[n // 2: 2 * (n // 2)]))
  return out


def w2_matched(X, Y, a=None, n_splits=N_SPLITS, seed=SPLIT_SEED):
  """W2 at the size of half the target: over n_splits seeded splits of Y into halves A and B, the mean W2 of
  a seeded half-size sample of X (drawn by weight a, without replacement) against B, and of A against B
  (the floor: two samples of the same observed day). Returns (method, floor)."""
  rng = np.random.default_rng(seed + 1)
  a = _weights(a, len(X))
  method, floor = [], []
  for A, B in splits(len(Y), n_splits, seed):
    pick = rng.choice(len(X), size=len(B), replace=False, p=a)
    method.append(w2(X[pick], Y[B]))
    floor.append(w2(Y[A], Y[B]))
  return float(np.mean(method)), float(np.mean(floor))
