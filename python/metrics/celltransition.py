"""Score a cell transition matrix: where does each cell go at the next timepoint? Higher is better.

Metrics:
  transition_accuracy  share of the mass of a row that lands on cells of the same tissue,
                       averaged over the cells that have a next timepoint. Tissues persist
                       between consecutive days, so a good map keeps most mass in-tissue.
  neighborhood_similarity  per pair of timepoints: fit a rotation, scale and translation from the
                           positions of the cells to the mean position of their descendants; R^2 of
                           that fit, averaged over pairs (weighted by cells). A map that keeps the
                    layout of the embryo scores near 1, whatever frame each section is in.
  rows_covered      share of the cells with a next timepoint whose row has any mass.
  descendant_distance_<space>  LOWER is better. How close a cell's descendants are to each
                    other, in expression (X_pca, all PCs) and in physical space (X_spatial:
                    obsm["spatial"], the positions within the next-timepoint section).
                    For cell i with row p = P_i / sum(P_i):
                        D_i = sum_jk p_j p_k ||e_j - e_k||   (Euclidean, all dimensions)
                    divided by the mean distance between two random cells of the next
                    timepoint, then averaged over the cells with a next timepoint. A random
                    map scores about 1; descendants that form one tight group score near 0.
                    A cell mapped to a single descendant scores 0 whatever that descendant is,
                    so read it with effective_descendants.
  effective_descendants  descriptive, not better or worse: exp(entropy) of the rows, averaged.
"""

import argparse
import json

import anndata as ad
import numpy as np
import scipy.sparse as sp

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", required=True, help="The input of the methods, with obs label and obsm spatial.")
parser.add_argument("--input_prediction", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

data = ad.read_zarr(args.input)
pred = ad.read_zarr(args.input_prediction)
if list(pred.obs_names) != list(data.obs_names.astype(str)):
  raise SystemExit("The prediction does not have the cells of the input, in the same order")

P = sp.csr_matrix(pred.obsp["coupling"], dtype=np.float64)
t_next = pred.obs["t_next"].to_numpy(dtype=float)
has_next = np.isfinite(t_next)
mass = np.asarray(P.sum(axis=1)).ravel()
labels = data.obs["label"].astype(str).to_numpy()
codes = np.unique(labels, return_inverse=True)[1]
xy = np.asarray(data.obsm["spatial"], dtype=np.float64)
time = data.obs["time"].to_numpy(dtype=float)

# same label: sum over j of P_ij [label_i == label_j]
coo = P.tocoo()
same = np.bincount(coo.row, weights=coo.data * (codes[coo.row] == codes[coo.col]), minlength=P.shape[0])
rows = has_next & (mass > 0)
same_label = float((same[rows] / mass[rows]).mean()) if rows.any() else 0.0

# spatial: similarity (rotation + scale + translation) from cell positions to descendant positions
r2s, weights = [], []
for t in np.unique(time[has_next]):
  src = np.flatnonzero((time == t) & rows)
  if len(src) < 3:
    continue
  a = xy[src] - xy[src].mean(axis=0)
  b = (P[src] @ xy) / mass[src, None]
  b = b - b.mean(axis=0)
  u, s, vt = np.linalg.svd(a.T @ b)
  d = np.sign(np.linalg.det(u @ vt))
  D = np.diag([1.0] * (a.shape[1] - 1) + [d])
  R = u @ D @ vt
  c = (s * np.diag(D)).sum() / (a**2).sum()
  resid = b - c * a @ R
  r2s.append(1 - (resid**2).sum() / max((b**2).sum(), 1e-300))
  weights.append(len(src))
spatial_rigid_r2 = float(np.average(r2s, weights=weights)) if r2s else 0.0

# descendant distance: mean pairwise distance among the descendants of every cell, per space
coo = P[rows].tocoo()  # rows of the cells with a next timepoint and some mass
row_ids = np.flatnonzero(rows)
p_norm = coo.data / mass[row_ids][coo.row]
order = np.lexsort((coo.col, coo.row))
r_sorted, c_sorted, p_sorted = coo.row[order], coo.col[order], p_norm[order]
counts = np.bincount(r_sorted, minlength=len(row_ids))
starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
slot = np.arange(len(r_sorted)) - starts[r_sorted]
K = max(int(counts.max()) if len(counts) else 1, 1)
# padded descendants: column index and weight per (row, slot); padding has weight 0
pad_col = np.zeros((len(row_ids), K), dtype=np.int64)
pad_w = np.zeros((len(row_ids), K))
pad_col[r_sorted, slot] = c_sorted
pad_w[r_sorted, slot] = p_sorted
effective = np.exp(-np.where(pad_w > 0, pad_w * np.log(np.where(pad_w > 0, pad_w, 1)), 0).sum(axis=1))

rng = np.random.default_rng(0)
# expression (PCs) and physical positions. All descendants of a cell lie in the same
# next-timepoint section, so their physical distances do not depend on how that section is
# placed or rotated.
spaces = {"X_pca": "X_pca", "X_spatial": "spatial"}
descendant_distance = {}
for name, key in spaces.items():
  emb = np.asarray(data.obsm[key], dtype=np.float64)
  sq = (emb**2).sum(axis=1)
  dist = np.empty(len(row_ids))
  chunk = max(1, int(5e6 // (K * K + K * emb.shape[1])))  # about 40 MB per temporary array
  for start in range(0, len(row_ids), chunk):
    sl = slice(start, start + chunk)
    e = emb[pad_col[sl]]  # rows x K x dims
    w = pad_w[sl]
    gram = np.einsum("rkd,rld->rkl", e, e)
    n2 = sq[pad_col[sl]]
    d2 = np.maximum(n2[:, :, None] + n2[:, None, :] - 2 * gram, 0.0)
    dist[sl] = np.einsum("rk,rkl,rl->r", w, np.sqrt(d2), w)
  # reference: mean distance between two random cells of the next timepoint
  ratio = np.empty(len(row_ids))
  for t1 in np.unique(t_next[row_ids]):
    cells = np.flatnonzero(time == t1)
    a, b = rng.choice(cells, 20_000), rng.choice(cells, 20_000)
    ref = np.linalg.norm(emb[a] - emb[b], axis=1).mean()
    sel = t_next[row_ids] == t1
    ratio[sel] = dist[sel] / ref
  descendant_distance[f"descendant_distance_{name}"] = float(ratio.mean()) if len(ratio) else float("nan")

metrics = {
  "transition_accuracy": same_label,
  "neighborhood_similarity": spatial_rigid_r2,
  "rows_covered": float(rows.sum() / max(has_next.sum(), 1)),
  **descendant_distance,
  "effective_descendants": float(effective.mean()) if len(effective) else float("nan"),
}
print(metrics, flush=True)
with open(args.output, "w") as f:
  json.dump(
    {
      "dataset_id": pred.uns["dataset_id"],
      "normalization_id": pred.uns["normalization_id"],
      "method_id": pred.uns["method_id"],
      "task_id": "celltransition",
      "metric_ids": list(metrics),
      "metric_values": list(metrics.values()),
    },
    f,
    indent=2,
  )
