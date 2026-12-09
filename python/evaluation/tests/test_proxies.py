"""Proxies: identity maps, hand-computed values, ties and degenerate inputs."""

import numpy as np

import proxies as px

RNG = np.random.default_rng(0)


def rotated(xy, degrees, shift):
  t = np.deg2rad(degrees)
  R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
  return xy @ R.T + shift


def test_identity_map_scores_perfectly():
  src_xy = RNG.normal(size=(50, 2))
  tgt_xy = rotated(src_xy, 30, [5.0, -2.0])  # each target is its source, moved and rotated
  q = RNG.normal(size=(50, 4))
  P = np.eye(50)
  bary = px.barycentres(P, tgt_xy)
  geo = px.geometry_correlation(src_xy, bary)
  assert np.isclose(geo["pearson"], 1) and np.isclose(geo["spearman"], 1)
  assert px.knn_overlap(src_xy, bary, k=15) == (1.0, 15)
  assert np.isclose(px.similarity_r2(src_xy, bary), 1)
  change = px.expression_change(P, q, q)
  assert np.isclose(change["mass_weighted"], 0) and np.isclose(change["source_equal"], 0)
  assert px.effective_number(P[0]) == 1.0


def test_mirrored_map_keeps_distances_but_not_similarity_r2():
  src_xy = RNG.normal(size=(40, 2))
  mirrored = src_xy * [-1, 1]
  geo = px.geometry_correlation(src_xy, mirrored)
  assert np.isclose(geo["pearson"], 1)
  assert px.similarity_r2(src_xy, mirrored) < 0.5


def test_barycentres_use_row_normalised_rows_and_skip_empty_rows():
  P = np.array([[0.2, 0.2, 0.0], [0.0, 0.0, 0.0]])
  Y = np.array([[0.0, 0.0], [2.0, 0.0], [9.0, 9.0]])
  bary = px.barycentres(P, Y)
  np.testing.assert_allclose(bary[0], [1.0, 0.0])  # midpoint of the two descendants
  assert np.isnan(bary[1]).all()


def test_knn_overlap_degenerate_sizes_and_determinism():
  assert px.knn_overlap(np.zeros((1, 2)), np.zeros((1, 2))) == (None, 0)
  two = np.array([[0.0, 0.0], [1.0, 0.0]])
  assert px.knn_overlap(two, two, k=15) == (1.0, 1)  # k = min(15, n - 1)
  grid = np.array([[x, y] for x in range(4) for y in range(4)], dtype=float)  # many tied distances
  shuffled = grid[RNG.permutation(len(grid))]
  first, second = px.knn_overlap(grid, shuffled, k=3), px.knn_overlap(grid, shuffled, k=3)
  assert first == second
  idx = px.knn_indices(grid, 3)
  assert not (idx == np.arange(len(grid))[:, None]).any()  # self excluded


def test_geometry_correlation_sampling_is_seeded_and_constant_input_is_not_scored():
  src = RNG.normal(size=(30, 2))
  bary = src + RNG.normal(scale=0.1, size=(30, 2))
  a = px.geometry_correlation(src, bary, max_pairs=100, seed=0)
  b = px.geometry_correlation(src, bary, max_pairs=100, seed=0)
  assert a == b and a["n_pairs"] < 435
  constant = px.geometry_correlation(src, np.ones((30, 2)))
  assert constant["pearson"] is None and constant["reason"] == "constant distances"
  assert px.geometry_correlation(src[:2], bary[:2])["pearson"] is None


def test_expression_change_hand_values():
  P = np.array([[0.25, 0.75], [0.0, 0.0]])
  q_src = np.array([[0.0], [5.0]])
  q_tgt = np.array([[1.0], [2.0]])
  change = px.expression_change(P, q_src, q_tgt)
  assert np.isclose(change["mass_weighted"], 0.25 * 1 + 0.75 * 4)  # 3.25; the empty row is skipped
  # rows that lost mass (chained maps): mass-weighted and source-equal differ
  P2 = np.array([[0.5, 0.0], [0.0, 1.0]])
  q_src2 = np.array([[0.0], [0.0]])
  change2 = px.expression_change(P2, q_src2, q_tgt)
  assert np.isclose(change2["mass_weighted"], (0.5 * 1 + 1.0 * 4) / 1.5)
  assert np.isclose(change2["source_equal"], (1 + 4) / 2)


def test_domain_matrices_and_coherence():
  # two sources of tissue A: one splits evenly over X and Y, the other goes to X only; one source
  # of tissue B lost all its mass
  P = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  S, M, rows, cols, n_src = px.domain_matrices(P, ["A", "A", "B"], ["X", "Y", "Z"])
  assert list(rows) == ["A", "B"] and list(cols) == ["X", "Y", "Z"]
  np.testing.assert_allclose(S, [[1.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
  np.testing.assert_allclose(M, [[0.75, 0.25, 0.0], [0.0, 0.0, 0.0]])  # B keeps no mass: its row sums to 0
  forward, reverse = px.domain_coherence(S)
  assert np.isclose(forward[0], np.exp(-(0.75 * np.log(0.75) + 0.25 * np.log(0.25))))
  assert forward[1] is None and reverse[2] is None
  even, _ = px.domain_coherence(np.array([[1.0, 1.0]]))
  assert np.isclose(even[0], 2.0)
  coherent, _ = px.domain_coherence(np.array([[3.0, 0.0]]))
  assert coherent[0] == 1.0


def test_same_label_mass():
  P = np.array([[0.25, 0.75], [1.0, 0.0], [0.0, 0.0]])
  value, absent = px.same_label_mass(P, ["A", "B", "A"], ["A", "C"])
  assert np.isclose(value, (0.25 + 0.0) / 2)  # empty rows skipped
  assert absent == 1  # B is not among the target labels


def test_effective_targets_identity_and_uniform():
  assert np.isclose(px.effective_targets(np.eye(5)), 1.0)
  assert np.isclose(px.effective_targets(np.full((3, 8), 1 / 8)), 8.0)
  assert px.effective_targets(np.zeros((2, 2))) is None


def test_expression_knn_and_distance_correlation_identity():
  # the transcriptomic proxies (PX13-PX15) reuse knn_overlap and geometry_correlation on PCA coordinates
  rng = np.random.default_rng(5)
  q = rng.normal(size=(40, 50))
  bary = px.barycentres(np.eye(40), q)
  assert np.isclose(px.knn_overlap(q, bary, 15)[0], 1.0)
  assert np.isclose(px.geometry_correlation(q, bary)["spearman"], 1.0)
