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

metrics = {
  "transition_accuracy": same_label,
  "neighborhood_similarity": spatial_rigid_r2,
  "rows_covered": float(rows.sum() / max(has_next.sum(), 1)),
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
