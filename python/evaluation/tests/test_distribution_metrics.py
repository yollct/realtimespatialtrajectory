"""W2, MMD and their helpers on cases with known answers."""

import numpy as np

import distribution_metrics as dm


def test_w2_identical_shift_symmetry_and_weights():
  rng = np.random.default_rng(0)
  X = rng.normal(size=(60, 3))
  v = np.array([0.5, -1.0, 2.0])
  assert np.isclose(dm.w2(X, X), 0.0, atol=1e-7)
  assert np.isclose(dm.w2(X, X + v), np.linalg.norm(v))  # a rigid shift moves every point by v
  Y = rng.normal(size=(40, 3))
  assert np.isclose(dm.w2(X, Y), dm.w2(Y, X))
  # weight 2 on a point equals the point listed twice
  doubled = np.vstack([X, X[:1]])
  w = np.ones(60)
  w[0] = 2
  assert np.isclose(dm.w2(doubled, Y), dm.w2(X, Y, a=w))


def test_rms_spread_and_ess():
  Y = np.array([[0.0, 0.0], [2.0, 0.0]])
  assert np.isclose(dm.rms_spread(Y), 1.0)
  assert np.isclose(dm.ess(np.ones(7)), 7.0)
  assert np.isclose(dm.ess([1.0, 0.0, 0.0]), 1.0)


def test_mmd_same_distribution_near_zero_shift_positive():
  rng = np.random.default_rng(1)
  X, Y = rng.normal(size=(300, 4)), rng.normal(size=(300, 4))
  sigma = dm.global_sigma(np.vstack([X, Y]))
  same = dm.mmd2(X, Y, sigma)
  shifted = dm.mmd2(X, Y + 1.0, sigma)
  assert abs(same) < 0.01 and shifted > 10 * abs(same) and shifted > 0.05
  assert np.isclose(dm.mmd2(X, Y, sigma), dm.mmd2(Y, X, sigma))


def test_matched_w2_floor_and_same_distribution():
  rng = np.random.default_rng(2)
  Y = rng.normal(size=(200, 3))
  method, floor = dm.w2_matched(rng.normal(size=(200, 3)), Y, n_splits=4)
  assert floor > 0 and abs(method - floor) / floor < 0.5
  far, _ = dm.w2_matched(rng.normal(size=(200, 3)) + 3.0, Y, n_splits=4)
  assert far > 2 * floor
