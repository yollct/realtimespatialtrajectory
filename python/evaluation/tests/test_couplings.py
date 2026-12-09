"""Mappings: validation, row normalisation, chaining, comparison."""

import numpy as np
import pytest
import scipy.sparse as sp

from couplings import (Block, adjacent_blocks, chain, compare_couplings, horizon_levels, horizons, row_normalise,
                       validate_coupling)

# 5 cells: two at t=0, two at t=1, one at t=2
TIMES = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
NAMES = ["a", "b", "c", "d", "e"]


def good_coupling():
  C = np.zeros((5, 5))
  C[0, 2], C[0, 3] = 0.5, 0.5  # a -> c, d
  C[1, 3] = 1.0  # b -> d
  C[2, 4], C[3, 4] = 1.0, 1.0  # c, d -> e
  return C


def test_row_normalise_keeps_zero_rows_zero():
  P, mass = row_normalise([[1, 3], [0, 0], [2, 2]])
  np.testing.assert_array_equal(P, [[0.25, 0.75], [0, 0], [0.5, 0.5]])
  np.testing.assert_array_equal(mass, [4, 0, 4])


def test_validate_accepts_a_good_coupling():
  t_next = [1, 1, 2, 2, np.nan]
  check = validate_coupling(good_coupling(), NAMES, NAMES, TIMES, t_next)
  assert check["ok"], check


@pytest.mark.parametrize("break_it, error", [
  (lambda C: C.__setitem__((0, 2), np.nan), "finite"),
  (lambda C: C.__setitem__((0, 2), -0.1), "nonnegative"),
  (lambda C: C.__setitem__((0, 4), 0.3), "next_timepoint_only"),  # skips a timepoint
  (lambda C: C.__setitem__((2, 0), 0.3), "next_timepoint_only"),  # goes back in time
  (lambda C: C.__setitem__((4, 2), 0.3), "last_timepoint_rows_empty"),
])
def test_validate_rejects_broken_couplings(break_it, error):
  C = good_coupling()
  break_it(C)
  check = validate_coupling(C, NAMES, NAMES, TIMES)
  assert not check["ok"] and error in check["errors"]


def test_validate_rejects_shape_and_cell_mismatches():
  assert "shape" in validate_coupling(np.zeros((4, 4)), NAMES[:4], NAMES, TIMES)["errors"]
  assert "same_cells_same_order" in validate_coupling(good_coupling(), NAMES[::-1], NAMES, TIMES)["errors"]


def test_rectangular_one_to_many_block():
  times = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
  C = np.zeros((5, 5))
  C[0, 2], C[0, 3] = 0.2, 0.2
  C[1, 4] = 0.6
  [block] = adjacent_blocks(sp.csr_matrix(C), times)
  assert block.P.shape == (2, 3)
  np.testing.assert_allclose(block.P, [[0.5, 0.5, 0], [0, 0, 1]])
  np.testing.assert_allclose(block.T, [[0.2, 0.2, 0], [0, 0, 0.6]])
  np.testing.assert_array_equal(block.src, [0, 1])
  np.testing.assert_array_equal(block.tgt, [2, 3, 4])


def block(P, src, tgt, t0, t1, n=1):
  return Block(np.array(src), np.array(tgt), t0, t1, n, np.array(P, dtype=float))


def test_chain_dimensions_and_exact_probabilities():
  a = block([[0.5, 0.5], [0, 0]], [0, 1], [2, 3], 0, 1)
  b = block([[1, 0, 0], [0, 0.25, 0.75]], [2, 3], [4, 5, 6], 1, 2)
  c = chain(a, b)
  assert c.P.shape == (2, 3) and c.n_steps == 2 and (c.t0, c.t1) == (0, 2)
  np.testing.assert_array_equal(c.P, [[0.5, 0.125, 0.375], [0, 0, 0]])  # exact (dyadic values)


def test_chain_does_not_renormalise_lost_mass():
  a = block([[0.5, 0.5]], [0], [1, 2], 0, 1)
  b = block([[1.0, 0.0], [0.0, 0.0]], [1, 2], [3, 4], 1, 2)  # cell 2 has no descendants
  c = chain(a, b)
  np.testing.assert_array_equal(c.P, [[0.5, 0.0]])
  assert c.row_mass[0] == 0.5


def test_chain_aligns_intermediate_ids_and_rejects_mismatches():
  a = block([[0.5, 0.5], [1.0, 0.0]], [0, 1], [2, 3], 0, 1)
  b = block([[1.0, 0.0], [0.0, 1.0]], [2, 3], [4, 5], 1, 2)
  b_permuted = block([[0.0, 1.0], [1.0, 0.0]], [3, 2], [4, 5], 1, 2)  # same map, rows stored in another order
  np.testing.assert_array_equal(chain(a, b).P, chain(a, b_permuted).P)
  with pytest.raises(ValueError):
    chain(a, block([[1.0], [1.0]], [2, 9], [4], 1, 2))


def test_horizons_cover_every_start_and_length():
  blocks = [block([[1.0]], [i], [i + 1], float(i), float(i + 1)) for i in range(7)]  # 8 timepoints
  maps = list(horizons(blocks))
  assert len(maps) == 28
  for start, h, b in maps:
    assert b.n_steps == h and b.t0 == start and b.t1 == start + h
  assert [h for h, _ in horizon_levels(blocks)] == list(range(1, 8))


def test_compare_couplings():
  C = sp.csr_matrix(good_coupling())
  same = compare_couplings(C, C, TIMES)
  assert all(v["rows_identical_support"] == 1.0 and v["max_abs_diff"] == 0.0 for v in same.values())
  D = good_coupling()
  D[1, 3], D[1, 2] = 0.0, 1.0
  changed = compare_couplings(C, sp.csr_matrix(D), TIMES)["0->1"]
  assert changed["rows_identical_support"] == 0.5 and changed["max_abs_diff"] == 1.0
