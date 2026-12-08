"""Predict the descendants of every cell with SOCS (Bryan, Farhi & Cleary 2025).

SOCS solves a fused unbalanced Gromov-Wasserstein problem for each pair of consecutive
timepoints: expression distances between the two timepoints, and spatial distances within
each of them. The map from one timepoint to the next becomes the rows of the coupling: row i
spreads cell i over its predicted descendants at the next timepoint.

SOCS builds dense n x n matrices per timepoint, so give it a few thousand cells per timepoint
at most. It is not pip-installable: clone https://github.com/algo-bio-lab/SOCS and pass the
clone as --socs_repo. It needs its own environment (torch, POT, fugw), not the one of this
repository.

Like any Gromov-Wasserstein method, SOCS cannot tell a section from its mirror image or
rotation by the spatial term alone, so check the orientation of the maps.
"""

import argparse
import os
import sys
import types

import anndata as ad
import numpy as np
import scipy.sparse as sp

METHOD_ID = "socs"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", default="output/python/input.anndata.zarr")
parser.add_argument("--output", default=f"output/python/{METHOD_ID}/prediction.anndata.zarr")
parser.add_argument("--socs_repo", default="tools/SOCS", help="Clone of github.com/algo-bio-lab/SOCS.")
parser.add_argument("--n_pcs", type=int, default=50, help="Number of PCs of `X_pca` used as expression.")
parser.add_argument("--alpha", type=float, default=0.5, help="Expression vs geometry trade-off.")
parser.add_argument("--epsilon", type=float, default=0.01, help="Entropic regularization.")
parser.add_argument("--rho1", type=float, default=100.0, help="Unbalancedness of the rows.")
parser.add_argument("--rho2", type=float, default=100.0, help="Unbalancedness of the columns.")
parser.add_argument("--max_iters", type=int, default=1000, help="Outer iterations, all of which are run.")
parser.add_argument("--solver", choices=["fugw_cpu", "fugw_gpu"], default="fugw_cpu")
parser.add_argument(
  "--coupling_k",
  type=int,
  default=50,
  help="Entries kept per row of the coupling, renormalized to sum to 1.",
)
args = parser.parse_args()

print("Reading input file", flush=True)
adata = ad.read_zarr(args.input)
missing = [key for key in ["time"] if key not in adata.obs] + [
  key for key in ["spatial", "X_pca"] if key not in adata.obsm
]
if missing:
  sys.exit(f"{args.input} lacks {', '.join(missing)}")
time = adata.obs["time"].to_numpy(dtype=float)
times = np.sort(np.unique(time))
print(f"Found {len(times)} timepoints: {', '.join(map(str, times))}", flush=True)
if len(times) < 2:
  sys.exit(f"Need at least two timepoints, got {times}")

print("Loading SOCS", flush=True)
# socs/__init__.py also imports socs.analysis (diffxpy, shapely, ...), which the solver never
# uses. Registering the package without running its __init__ needs only torch, POT and fugw.
socs_dir = os.path.join(os.path.abspath(args.socs_repo), "socs")
if not os.path.isfile(os.path.join(socs_dir, "ot", "socs_model.py")):
  sys.exit(f"No socs/ot/socs_model.py in {args.socs_repo}: git clone https://github.com/algo-bio-lab/SOCS")
package = types.ModuleType("socs")
package.__path__ = [socs_dir]
sys.modules["socs"] = package
from socs.ot.socs_model import SOCSModel  # noqa: E402

# the expression is the first PCs; one "structure" for all cells switches the structural term off
n_pcs = min(args.n_pcs, adata.obsm["X_pca"].shape[1])
adata.obsm["socs_expr"] = np.ascontiguousarray(adata.obsm["X_pca"][:, :n_pcs], dtype=np.float64)
adata.obs["socs_struct"] = "all"
model = SOCSModel(
  adata, time_key="time", spatial_key="spatial", expr_key="socs_expr", struct_key="socs_struct"
)

rows, cols, vals = [], [], []
t_next = np.full(adata.n_obs, np.nan)
for t0, t1 in zip(times[:-1], times[1:]):
  source = np.flatnonzero(time == t0)
  target = np.flatnonzero(time == t1)
  print(f"Mapping time {t0:g} to {t1:g}: {len(source)} x {len(target)} cells", flush=True)
  tmap = model.infer_map(
    t0,
    t1,
    alpha=args.alpha,
    epsilon=args.epsilon,
    rho1=args.rho1,
    rho2=args.rho2,
    max_iters=args.max_iters,
    struct_excl=[],
    method=args.solver,
    verbose=True,
  )
  tmap = np.asarray(tmap, dtype=np.float64)
  if tmap.shape != (len(source), len(target)) or not np.isfinite(tmap).all():
    sys.exit(f"SOCS returned a {tmap.shape} map with non-finite entries; try a larger --epsilon")

  # keep the k largest entries per row, and renormalize the row to sum to 1
  k = min(args.coupling_k, len(target))
  top = np.argpartition(-tmap, k - 1, axis=1)[:, :k]
  top_vals = np.take_along_axis(tmap, top, axis=1)
  row_sums = top_vals.sum(axis=1, keepdims=True)
  top_vals = np.divide(top_vals, row_sums, out=np.zeros_like(top_vals), where=row_sums > 0)
  rows.append(np.repeat(source, k))
  cols.append(target[top.ravel()])
  vals.append(top_vals.ravel())
  t_next[source] = t1

print("Writing output file", flush=True)
coupling = sp.csr_matrix(
  (np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
  shape=(adata.n_obs, adata.n_obs),
)
coupling.eliminate_zeros()
output = ad.AnnData(
  obs={"t_next": t_next},
  obsp={"coupling": coupling},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": METHOD_ID,
  },
)
output.obs_names = adata.obs_names
output.write_zarr(args.output)
