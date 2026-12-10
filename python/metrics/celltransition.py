"""Score a cell transition matrix: where does each cell go at the next timepoint? Higher is better.

Metrics:
  transition_accuracy_mapped  only with --label_mapping. Every (ancestor label, descendant label)
                       pair is allowed (same label, or a differentiation edge of the mapping),
                       uncertain (listed as such in the mapping) or forbidden (anything else).
                       Per cell: allowed mass / (allowed + forbidden mass); the uncertain mass
                       counts neither way. Cells whose mass is all uncertain are left out.
  (neighborhood_similarity: disabled for now; the code is commented out below.)
  mapped_descendants  share of the cells with a next timepoint that have any descendant (a row
                    with mass). The other metrics are averaged over these cells only.
  descendant_distance_<space>  LOWER is better. How close a cell's descendants are to each
                    other, in expression (X_pca, all PCs), in physical space (X_spatial:
                    obsm["spatial"], the positions within the next-timepoint section) and in
                    pseudotime (pseudotime: obs["dpt_pseudotime"], PAGA/DPT on the expression
                    of all timepoints together, if the input has it; cells DPT cannot reach
                    are left out).
                    For cell i with row p = P_i / sum(P_i):
                        D_i = sum_jk p_j p_k ||e_j - e_k||   (Euclidean, all dimensions)
                    divided by the mean distance between two random cells of the next
                    timepoint, then averaged over the cells with a next timepoint. A random
                    map scores about 1; descendants that form one tight group score near 0.
                    A cell mapped to a single descendant scores 0 whatever that descendant is,
                    so read it with effective_descendants.
  descendant_distance_<space>_lower / _upper  the range the score can take for this method,
                    keeping each row's own descendant weights and only moving where they land:
                      lower  the weights placed, largest first, on the row's main descendant and
                             its nearest cells at the next timepoint in that space (the tightest
                             group of that size around the cell the method chose).
                      upper  the weights placed on random cells of the next timepoint; in
                             expectation exactly 1 - sum_j p_j^2 (0 for one descendant, about 1
                             for many).
                    A score near _lower means the descendants are as tight as a group of that
                    size can be; near _upper means they are no closer than chance.
  effective_descendants  descriptive, not better or worse: exp(entropy) of the rows, averaged.
"""

import argparse
import json

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", required=True, help="The input of the methods, with obs label and obsm spatial.")
parser.add_argument("--input_prediction", required=True)
parser.add_argument("--output", required=True)
parser.add_argument(
  "--label_mapping",
  default=None,
  help="Optional CSV with columns ancestor,descendant[,status]: label transitions for "
  "transition_accuracy_mapped. status is 'allowed' (default when the column is absent or empty) or "
  "'uncertain' (not scored); every other pair is forbidden, except keeping the same label. "
  "Directed, not chained.",
)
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
label_names, codes = np.unique(labels, return_inverse=True)
xy = np.asarray(data.obsm["spatial"], dtype=np.float64)
time = data.obs["time"].to_numpy(dtype=float)

coo = P.tocoo()
rows = has_next & (mass > 0)

# with a label mapping: allowed pairs count, uncertain pairs are not scored, the rest is wrong
mapped_label = None
if args.label_mapping:
  import pandas as pd

  mapping = pd.read_csv(args.label_mapping, dtype=str, comment="#", skipinitialspace=True).dropna(how="all")
  if not {"ancestor", "descendant"} <= set(mapping.columns):
    raise SystemExit(f"{args.label_mapping} needs the columns ancestor,descendant[,status]")
  if "status" not in mapping:
    mapping["status"] = "allowed"
  mapping = mapping.fillna({"status": "allowed"}).apply(lambda c: c.str.strip())
  mapping["status"] = mapping["status"].str.lower()
  bad = sorted(set(mapping["status"]) - {"allowed", "uncertain"})
  if bad:
    raise SystemExit(f"{args.label_mapping}: status must be allowed or uncertain, not {bad}")
  both = mapping.groupby(["ancestor", "descendant"])["status"].nunique()
  if (both > 1).any():
    raise SystemExit(f"{args.label_mapping}: pairs both allowed and uncertain: {list(both[both > 1].index)}")
  index = {name: i for i, name in enumerate(label_names)}
  unknown = sorted((set(mapping["ancestor"]) | set(mapping["descendant"])) - set(index))
  if unknown:
    # a typo, or a label absent from this subsample: say so, use the rest
    print(f"label mapping: labels not in the data, ignored: {unknown}", flush=True)
  # 1 allowed, 0 forbidden, -1 uncertain; keeping the same label is always allowed
  status = np.zeros((len(label_names), len(label_names)), dtype=np.int8)
  for a, d, st in zip(mapping["ancestor"], mapping["descendant"], mapping["status"]):
    if a in index and d in index:
      status[index[a], index[d]] = 1 if st == "allowed" else -1
  np.fill_diagonal(status, 1)
  pair = status[codes[coo.row], codes[coo.col]]
  good = np.bincount(coo.row, weights=coo.data * (pair == 1), minlength=P.shape[0])
  unsure = np.bincount(coo.row, weights=coo.data * (pair == -1), minlength=P.shape[0])
  scored = mass - unsure
  keep = rows & (scored > 1e-9 * mass)  # all-uncertain rows leave a rounding remainder
  mapped_label = float((good[keep] / scored[keep]).mean()) if keep.any() else float("nan")
  print(
    f"label mapping: {int((status == 1).sum() - len(label_names))} allowed and {int((status == -1).sum())} uncertain "
    f"pairs besides the same label; {int(rows.sum() - keep.sum())} cells with only uncertain mass left out",
    flush=True,
  )

# neighborhood_similarity: disabled for now
# # spatial: similarity (rotation + scale + translation) from cell positions to descendant positions
# r2s, weights = [], []
# for t in np.unique(time[has_next]):
#   src = np.flatnonzero((time == t) & rows)
#   if len(src) < 3:
#     continue
#   a = xy[src] - xy[src].mean(axis=0)
#   b = (P[src] @ xy) / mass[src, None]
#   b = b - b.mean(axis=0)
#   u, s, vt = np.linalg.svd(a.T @ b)
#   d = np.sign(np.linalg.det(u @ vt))
#   D = np.diag([1.0] * (a.shape[1] - 1) + [d])
#   R = u @ D @ vt
#   c = (s * np.diag(D)).sum() / (a**2).sum()
#   resid = b - c * a @ R
#   r2s.append(1 - (resid**2).sum() / max((b**2).sum(), 1e-300))
#   weights.append(len(src))
# spatial_rigid_r2 = float(np.average(r2s, weights=weights)) if r2s else 0.0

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
spaces = {"X_pca": data.obsm["X_pca"], "X_spatial": data.obsm["spatial"]}
if "dpt_pseudotime" in data.obs:
  spaces["pseudotime"] = data.obs["dpt_pseudotime"].to_numpy(dtype=float)[:, None]


def pairwise_spread(emb, sq, cols, w):
  """sum_jk w_j w_k ||e_j - e_k|| per row, for padded descendant columns cols and weights w."""
  out = np.empty(len(cols))
  k = cols.shape[1]
  chunk = max(1, int(5e6 // (k * k + k * emb.shape[1])))  # about 40 MB per temporary array
  for start in range(0, len(cols), chunk):
    sl = slice(start, start + chunk)
    e = emb[cols[sl]]  # rows x K x dims
    gram = np.einsum("rkd,rld->rkl", e, e)
    n2 = sq[cols[sl]]
    d2 = np.maximum(n2[:, :, None] + n2[:, None, :] - 2 * gram, 0.0)
    out[sl] = np.einsum("rk,rkl,rl->r", w[sl], np.sqrt(d2), w[sl])
  return out


# the weights of each row, largest first, and its main (largest-weight) descendant; used by the
# bounds, which keep the weights and move the descendants
w_desc = -np.sort(-pad_w, axis=1)
main_desc = pad_col[np.arange(len(row_ids)), pad_w.argmax(axis=1)]
upper = 1.0 - (pad_w**2).sum(axis=1)  # random descendants, in units of the random-pair distance

descendant_distance = {}
for name, values in spaces.items():
  emb = np.asarray(values, dtype=np.float64)
  # NaN (cells DPT cannot reach) would also poison the zero-weight padding: compute on zeros,
  # then mark the rows that do have such a descendant
  missing = ~np.isfinite(emb).all(axis=1)
  bad_row = (missing[pad_col] & (pad_w > 0)).any(axis=1)
  emb = np.where(np.isfinite(emb), emb, 0.0)
  sq = (emb**2).sum(axis=1)
  dist = pairwise_spread(emb, sq, pad_col, pad_w)
  dist[bad_row] = np.nan
  # lower bound: the same weights on the main descendant and its nearest cells at t1
  tight_col = np.zeros_like(pad_col)
  ratio, lower = np.empty(len(row_ids)), np.empty(len(row_ids))
  for t1 in np.unique(t_next[row_ids]):
    cells = np.flatnonzero((time == t1) & ~missing)
    sel = np.flatnonzero(t_next[row_ids] == t1)
    k = min(K, len(cells))
    nn = cKDTree(emb[cells]).query(emb[main_desc[sel]], k=k)[1].reshape(len(sel), k)
    tight_col[sel, :k] = cells[nn]
    # reference: mean distance between two random cells of the next timepoint
    a, b = rng.choice(cells, 20_000), rng.choice(cells, 20_000)
    ref = np.linalg.norm(emb[a] - emb[b], axis=1).mean()
    ratio[sel] = dist[sel] / ref
    lower[sel] = pairwise_spread(emb, sq, tight_col[sel], w_desc[sel]) / ref
  # rows with an unreachable (NaN) descendant are NaN, and left out of all three
  ok = np.isfinite(ratio)
  key = f"descendant_distance_{name}"
  if ok.any():
    descendant_distance[key] = float(ratio[ok].mean())
    descendant_distance[f"{key}_lower"] = float(lower[ok].mean())
    descendant_distance[f"{key}_upper"] = float(upper[ok].mean())
  else:
    descendant_distance.update({key: float("nan"), f"{key}_lower": float("nan"), f"{key}_upper": float("nan")})

metrics = {
  **({"transition_accuracy_mapped": mapped_label} if mapped_label is not None else {}),
  # "neighborhood_similarity": spatial_rigid_r2,  # disabled for now
  "mapped_descendants": float(rows.sum() / max(has_next.sum(), 1)),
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
