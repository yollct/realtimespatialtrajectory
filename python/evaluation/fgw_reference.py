"""float64 reference for the FGW problem of the STORIES loss, used to check the plan ott-jax returned.

The STORIES loss scales its costs so that, with qw = quadratic_weight,
  M[i, j]  = (1 - qw) ||x_pred_i - y_j||^2                         (expression, linear term)
  C1[i, k] = sqrt(qw) ||s_i - s_k||^2, C2[j, l] = sqrt(qw) ||r_j - r_l||^2   (positions within each section)
and ott-jax 0.4.6 solves the entropic fused GW problem by mirror descent from the product plan (Peyre et al. 2016).
"""

import numpy as np
from scipy.spatial.distance import cdist


def scaled_costs(x_pred, y, space_x, space_y, quadratic_weight):
  qw = quadratic_weight
  M = (1 - qw) * cdist(x_pred, y, "sqeuclidean")
  C1 = np.sqrt(qw) * cdist(space_x, space_x, "sqeuclidean")
  C2 = np.sqrt(qw) * cdist(space_y, space_y, "sqeuclidean")
  return M, C1, C2


def quadratic_term(T, C1, C2):
  """Q(T) = sum_ijkl (C1_ik - C2_jl)^2 T_ij T_kl, with T's own marginals; O(n^3)."""
  p, q = T.sum(axis=1), T.sum(axis=0)
  return float(p @ (C1**2) @ p + q @ (C2**2) @ q - 2 * np.sum((C1 @ T @ C2) * T))


def quadratic_term_brute(T, C1, C2):
  """The same by the 4-index sum; for tests on tiny problems only."""
  n, m = T.shape
  total = 0.0
  for i in range(n):
    for j in range(m):
      for k in range(n):
        for l in range(m):  # noqa: E741
          total += (C1[i, k] - C2[j, l]) ** 2 * T[i, j] * T[k, l]
  return total


def kl_to_product(T, a=None, b=None):
  """KL(T || a b^T) = sum T log(T / (a_i b_j)) (0 log 0 = 0); a, b default to uniform.

  ott-jax's reported cost carries epsilon times this (its Sinkhorn kernel is relative to the marginals); for uniform
  marginals it is sum T log T + log(n m), so it differs from -epsilon H(T) by the constant epsilon log(n m)."""
  n, m = T.shape
  a = np.full(n, 1.0 / n) if a is None else np.asarray(a, dtype=np.float64)
  b = np.full(m, 1.0 / m) if b is None else np.asarray(b, dtype=np.float64)
  positive = T > 0
  ratio = T[positive] / np.outer(a, b)[positive]
  return float((T[positive] * np.log(ratio)).sum())


def objective_terms(T, M, C1, C2, epsilon, a=None, b=None):
  """linear <M, T>, quadratic Q(T), entropy epsilon * KL(T || a b^T), and two totals:
  reported   = linear + quadratic + entropy: what ott's reg_gw_cost reports at a fixed point
  stationary = linear + quadratic / 2 + entropy: what its mirror-descent fixed point minimises (no factor 2 in
               the linearised quadratic cost)"""
  linear, quadratic, entropy = float(np.sum(M * T)), quadratic_term(T, C1, C2), epsilon * kl_to_product(T, a, b)
  return {"linear": linear, "quadratic": quadratic, "entropy": entropy,
          "reported": linear + quadratic + entropy, "stationary": linear + quadratic / 2 + entropy}


def pot_parameters(quadratic_weight, epsilon):
  """POT's entropic FGW parameters with the same fixed point as ott's, on the unscaled costs.

  POT linearises the quadratic term with its full gradient 2 L(x)T, ott with L(x)T: matching
  (1 - alpha) M + 2 alpha L(x)T to c * ((1 - qw) M + qw L(x)T) gives alpha = qw / (2 - qw) and
  epsilon' = c * epsilon with c = 2 / (2 - qw)."""
  qw = quadratic_weight
  return {"alpha": qw / (2 - qw), "epsilon": 2 * epsilon / (2 - qw)}
