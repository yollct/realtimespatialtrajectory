"""Gene-level consistency (PX16) and marker gene dynamics (PX17, PX18) on cases with known answers."""

import numpy as np
import pandas as pd

import gene_metrics as gm


def _data(n=120, genes=30, seed=0):
  rng = np.random.default_rng(seed)
  labels = np.array(["A", "B", "C"])[np.arange(n) % 3]
  x = rng.gamma(2.0, 1.0, size=(n, genes)) * (rng.random((n, genes)) > 0.3)
  for k, a in enumerate("ABC"):  # genes 0, 1, 2 mark tissues A, B, C
    x[labels == a, k] += 5.0
  return x, labels


def test_gene_consistency_identity_is_one_and_permutation_near_zero():
  x, _ = _data()
  genes = gm.genes_for(x, x)
  value, r = gm.gene_consistency(np.eye(len(x)), x, x, genes)
  assert np.isclose(value, 1.0) and np.allclose(r[genes], 1.0)
  perm = np.random.default_rng(1).permutation(len(x))
  value_perm, _ = gm.gene_consistency(np.eye(len(x))[perm], x, x, genes)
  assert abs(value_perm) < 0.2


def test_gene_consistency_uniform_rows_have_no_value():
  x, _ = _data()
  uniform = np.full((len(x), len(x)), 1.0 / len(x))
  value, _ = gm.gene_consistency(uniform, x, x, gm.genes_for(x, x))
  assert value is None  # descendants all identical: no correlation is defined


def test_select_markers_finds_the_planted_genes_deterministically():
  x, labels = _data()
  times = np.zeros(len(x))
  names = np.array([f"g{i}" for i in range(x.shape[1])])
  first = gm.select_markers(x, labels, times, names, n_markers=3)
  second = gm.select_markers(x, labels, times, names, n_markers=3)
  pd.testing.assert_frame_equal(first, second)
  top = first[first["rank"] == 1].set_index("label")["gene_index"]
  assert top.to_dict() == {"A": 0, "B": 1, "C": 2}


def test_marker_dynamics_identity_uniform_and_same_tissue():
  x, labels = _data()
  names = np.array([f"g{i}" for i in range(x.shape[1])])
  markers = gm.select_markers(x, labels, np.zeros(len(x)), names, n_markers=10)
  identity = gm.marker_dynamics(np.eye(len(x)), x, x, labels, labels, markers)
  assert np.isclose(identity["px17"], 1.0) and np.isclose(identity["px18"], 1.0)
  uniform = gm.marker_dynamics(np.full((len(x), len(x)), 1.0 / len(x)), x, x, labels, labels, markers)
  assert np.isclose(uniform["px17"], 0.0)
  # a map that sends every bin to a random bin of its own tissue keeps the tissue signal
  rng = np.random.default_rng(3)
  P = np.zeros((len(x), len(x)))
  for i, a in enumerate(labels):
    P[i, rng.choice(np.flatnonzero(labels == a))] = 1.0
  same_tissue = gm.marker_dynamics(P, x, x, labels, labels, markers)
  assert same_tissue["px18"] > 0.9 and same_tissue["px17"] > 0.5


def test_marker_dynamics_needs_enough_pairs():
  x, labels = _data()
  markers = gm.select_markers(x, labels, np.zeros(len(x)), np.arange(x.shape[1]).astype(str), n_markers=2)
  out = gm.marker_dynamics(np.eye(len(x)), x, x, labels, labels, markers)  # 3 tissues x 2 markers < 20 pairs
  assert out["px17"] is None and out["n_pairs_px17"] == 6
