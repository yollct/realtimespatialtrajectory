"""The float64 FGW reference used to check the STORIES plans."""

import numpy as np

from fgw_reference import kl_to_product, objective_terms, pot_parameters, quadratic_term, quadratic_term_brute, scaled_costs


def test_quadratic_term_matches_the_four_index_sum():
  rng = np.random.default_rng(0)
  T = rng.random((4, 3))
  T /= T.sum()
  C1 = rng.random((4, 4))
  C1 = C1 + C1.T
  C2 = rng.random((3, 3))
  C2 = C2 + C2.T
  assert np.isclose(quadratic_term(T, C1, C2), quadratic_term_brute(T, C1, C2))


def test_kl_of_the_product_plan_is_zero_and_objective_adds_up():
  n, m = 5, 4
  product = np.full((n, m), 1.0 / (n * m))
  assert np.isclose(kl_to_product(product), 0.0)
  rng = np.random.default_rng(1)
  M, C1, C2 = scaled_costs(rng.normal(size=(n, 2)), rng.normal(size=(m, 2)), rng.normal(size=(n, 2)),
                           rng.normal(size=(m, 2)), 1e-3)
  terms = objective_terms(product, M, C1, C2, 0.01)
  assert np.isclose(terms["reported"], terms["linear"] + terms["quadratic"] + terms["entropy"])
  assert np.isclose(terms["stationary"], terms["linear"] + terms["quadratic"] / 2 + terms["entropy"])


def test_pot_parameters_give_the_same_linearised_cost():
  qw, eps = 1e-3, 0.01
  p = pot_parameters(qw, eps)
  c = 2 / (2 - qw)
  assert np.isclose(1 - p["alpha"], c * (1 - qw)) and np.isclose(2 * p["alpha"], c * qw)
  assert np.isclose(p["epsilon"], c * eps)
