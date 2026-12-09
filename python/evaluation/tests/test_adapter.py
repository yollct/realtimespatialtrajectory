"""The shared expression-only OT adapter."""

import inspect

import numpy as np
import pytest

from adapter import adapter_blocks, expression_ot

RNG = np.random.default_rng(1)


def test_recovers_a_permutation():
  x = RNG.normal(size=(20, 3))
  order = RNG.permutation(20)
  T, info = expression_ot(x[order], x)  # predicted state i is exactly target order[i]
  np.testing.assert_array_equal(np.argmax(T, axis=1), order)
  np.testing.assert_allclose(T.max(axis=1), 1 / 20)
  assert info["result_code"] == 1


def test_valid_coupling_with_uniform_marginals_and_deterministic():
  y, x = RNG.normal(size=(30, 4)), RNG.normal(size=(40, 4))
  T, _ = expression_ot(y, x)
  assert np.isfinite(T).all() and (T >= 0).all()
  np.testing.assert_allclose(T.sum(axis=1), 1 / 30, atol=1e-9)
  np.testing.assert_allclose(T.sum(axis=0), 1 / 40, atol=1e-9)
  T2, _ = expression_ot(y, x)
  np.testing.assert_array_equal(T, T2)


def test_uses_expression_only():
  assert list(inspect.signature(expression_ot).parameters) == ["y_pred", "x_target"]
  _, info = expression_ot(RNG.normal(size=(5, 2)), RNG.normal(size=(5, 2)))
  assert not (info["labels_used"] or info["positions_used"] or info["growth_weights_used"])


def test_rejects_missing_states_but_ignores_the_last_timepoint():
  y = RNG.normal(size=(5, 2))
  y[0] = np.nan
  with pytest.raises(ValueError):
    expression_ot(y, RNG.normal(size=(5, 2)))
  times = np.array([0.0, 0.0, 1.0, 1.0])
  states = np.vstack([RNG.normal(size=(2, 2)), np.full((2, 2), np.nan)])  # no prediction past the last time
  x = RNG.normal(size=(4, 2))
  [block], [record] = adapter_blocks(states, x, times)
  np.testing.assert_allclose(block.P.sum(axis=1), 1.0)
  assert record["n_source"] == 2 and record["n_target"] == 2
