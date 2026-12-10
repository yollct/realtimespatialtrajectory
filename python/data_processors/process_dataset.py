"""Split a spatial time-course dataset into train, test and solution files (+ the trajectory input).

A dataset is described by a JSON config (resources/datasets/<dataset_id>.json):

  path            the AnnData zarr store
  time_key        obs column naming the timepoint of each cell (e.g. "E9.5", or a section/batch)
  timepoints      {timepoint name: numeric time}, in developmental order; every cell's timepoint
                  must be listed. The numbers are the obs["time"] the trajectory tools see.
  label_key       obs column with the cell type / tissue label
  counts_layer    layer with the raw counts; X must hold the log-normalized expression
  spatial_key     obsm key with the positions (default "spatial")
  drop_labels     optional: labels whose cells are left out (e.g. "Unknown")
  test_timepoint  timepoint held out for label projection
  dataset_id, dataset_name, dataset_url, dataset_reference, dataset_summary, dataset_organism

The store can be larger than memory: only a stratified subsample of cells per timepoint is
read. Cells of test_timepoint are the test cells of label projection. The test file has no
labels: those are only in the solution file, which methods never see.
"""

import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from anndata.io import read_elem, sparse_dataset
from sklearn.decomposition import PCA

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--config", default="resources/datasets/stereoseq_mouseembryo.json", help="Dataset config (JSON).")
parser.add_argument("--input", default=None, help="Override the config's path to the zarr store.")
parser.add_argument("--output_train", default="output/python/train.anndata.zarr")
parser.add_argument("--output_test", default="output/python/test.anndata.zarr")
parser.add_argument("--output_solution", default="output/python/solution.anndata.zarr")
parser.add_argument(
  "--output_input",
  default=None,
  help="Optional: all kept cells in one file with a numeric obs['time'], for the trajectory methods",
)
parser.add_argument("--test_timepoint", default=None, help="Override the config's timepoint held out as test cells.")
parser.add_argument("--cells_per_timepoint", type=int, default=1000, help="0 keeps all cells")
parser.add_argument("--n_hvg", type=int, default=2000)
parser.add_argument("--n_pcs", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--n_neighbors", type=int, default=30, help="kNN graph for PAGA and DPT.")
args = parser.parse_args()
config = json.loads(open(args.config).read())
args.input = args.input or config["path"]
args.test_timepoint = args.test_timepoint or config["test_timepoint"]
timepoints = {str(k): float(v) for k, v in config["timepoints"].items()}
spatial_key = config.get("spatial_key", "spatial")

print(f"Reading metadata of {args.input}", flush=True)
store = zarr.open_group(args.input, mode="r")
obs = read_elem(store["obs"])
var = read_elem(store["var"])
# from here on: obs["timepoint"] and obs["annotation"], whatever the dataset calls them
obs["timepoint"] = obs[config["time_key"]].astype(str)
obs["annotation"] = obs[config["label_key"]].astype(str)
unknown = sorted(set(obs["timepoint"]) - set(timepoints))
if unknown:
  raise SystemExit(f"{args.config}: timepoints without a time in 'timepoints': {unknown}")
drop = set(config.get("drop_labels", []))
keep_cells = ~obs["annotation"].isin(drop).to_numpy()
if drop:
  print(f"Leaving out {int((~keep_cells).sum())} cells labelled {sorted(drop)}", flush=True)

# stratified subsample: the same number of cells from every timepoint
rng = np.random.default_rng(args.seed)
idx = []
for _, positions in obs[keep_cells].groupby("timepoint", observed=True).indices.items():
  positions = np.flatnonzero(keep_cells)[positions]
  n = len(positions) if args.cells_per_timepoint == 0 else min(args.cells_per_timepoint, len(positions))
  idx.append(rng.choice(positions, size=n, replace=False))
idx = np.sort(np.concatenate(idx))
print(f"Keeping {len(idx)} of {obs.shape[0]} cells", flush=True)

# read only the selected rows of the sparse matrices
print("Reading expression of the selected cells", flush=True)
normalized = sparse_dataset(store["X"])[idx].astype(np.float32)
counts = sparse_dataset(store["layers"][config["counts_layer"]])[idx].astype(np.int32)
spatial = np.asarray(store["obsm"][spatial_key][:][idx], dtype=np.float64)

adata = ad.AnnData(
  layers={"counts": counts, "normalized": normalized},
  obs=obs.iloc[idx].copy(),
  var=pd.DataFrame(index=var.index.astype(str)),
  obsm={"spatial": spatial},
)
adata.obs_names = adata.obs_names.astype(str)
adata.var_names_make_unique()

# drop genes without any counts in the subsample
adata = adata[:, np.asarray((adata.layers["counts"] > 0).sum(axis=0)).ravel() > 0].copy()

# highly variable genes: the genes with the highest variance of the normalized expression
x = adata.layers["normalized"]
mean = np.asarray(x.mean(axis=0)).ravel()
variance = np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean**2
adata.var["hvg_score"] = variance
adata.var["hvg"] = False
adata.var.iloc[np.argsort(-variance)[: args.n_hvg], adata.var.columns.get_loc("hvg")] = True

# PCA on the highly variable genes, fit on all kept cells as in the common datasets
print("Computing PCA", flush=True)
x_hvg = adata.layers["normalized"][:, adata.var["hvg"].to_numpy()].toarray()
adata.obsm["X_pca"] = PCA(n_components=args.n_pcs, random_state=args.seed).fit_transform(x_hvg).astype(np.float32)

uns = {
  **{key: config[key] for key in ["dataset_id", "dataset_name", "dataset_url", "dataset_reference",
                                  "dataset_summary", "dataset_organism"]},
  "dataset_description": (
    f"{config['dataset_name']}, all timepoints, subsampled to {len(idx)} cells "
    f"({args.cells_per_timepoint or 'all'} per timepoint)."
  ),
  "normalization_id": "log_normalized",
}



def dpt_pseudotime(x_pca, time, labels, n_neighbors, seed):
  """PAGA and diffusion pseudotime (DPT) on the cells of all timepoints together.

  Expression only (the PCs), as for single-cell data: positions are not used. The root is a
  cell of the earliest timepoint at one end of the first diffusion component; of the two ends,
  the one whose pseudotime agrees best with the real time (Spearman) is kept. PAGA abstracts
  the kNN graph into a graph of the tissues (obs label); scanpy's DPT does not use that graph,
  it is kept in uns["paga"] to inspect the connectivity the pseudotime runs through.

  Returns the pseudotime (NaN for cells the root cannot reach) and a dict of diagnostics."""
  import scanpy as sc
  from scipy.stats import spearmanr

  g = ad.AnnData(obs=pd.DataFrame({"label": pd.Categorical(labels)}), obsm={"X_pca": x_pca})
  g.obs_names = g.obs_names.astype(str)
  sc.pp.neighbors(g, n_neighbors=n_neighbors, use_rep="X_pca", random_state=seed)
  sc.tl.diffmap(g, random_state=seed)
  sc.tl.paga(g, groups="label")
  dc1 = g.obsm["X_diffmap"][:, 1]  # component 0 is the trivial, constant one
  first = np.flatnonzero(time == time.min())
  best = None
  for root in [first[np.argmin(dc1[first])], first[np.argmax(dc1[first])]]:
    g.uns["iroot"] = int(root)
    sc.tl.dpt(g)
    pt = g.obs["dpt_pseudotime"].to_numpy(dtype=float).copy()
    pt[~np.isfinite(pt)] = np.nan
    ok = np.isfinite(pt)
    rho = spearmanr(pt[ok], time[ok]).statistic
    if best is None or rho > best[1]:
      best = (pt, rho, int(root))
  pt, rho, root = best
  conn = g.uns["paga"]["connectivities"].toarray()
  info = {
    "root": root,
    "spearman_with_time": float(rho),
    "unreached_cells": int(np.isnan(pt).sum()),
    "paga_groups": list(g.obs["label"].cat.categories),
    "paga_connectivities": conn,
  }
  return pt, info


if args.output_input:
  # the trajectory methods (socs, stories) map every timepoint onto the next one
  print("Computing PAGA and DPT pseudotime on all timepoints together", flush=True)
  time_all = adata.obs["timepoint"].map(timepoints).to_numpy(dtype=float)
  pseudotime, pt_info = dpt_pseudotime(
    adata.obsm["X_pca"], time_all, adata.obs["annotation"].to_numpy(), args.n_neighbors, args.seed
  )
  print(
    f"DPT: root cell {pt_info['root']}, Spearman with time {pt_info['spearman_with_time']:.3f}, "
    f"{pt_info['unreached_cells']} cells unreached",
    flush=True,
  )
  output_input = ad.AnnData(
    layers={"counts": adata.layers["counts"], "normalized": adata.layers["normalized"]},
    obs=pd.DataFrame(
      {
        "time": time_all,
        "label": pd.Categorical(adata.obs["annotation"]),
        # used by the metrics only: a reference ordering of the cells, from expression alone
        "dpt_pseudotime": pseudotime,
      },
      index=pd.Index(adata.obs_names, dtype=object),
    ),
    var=adata.var[["hvg", "hvg_score"]],
    obsm={"X_pca": adata.obsm["X_pca"], "spatial": adata.obsm["spatial"]},
    uns={
      **{key: uns[key] for key in ["dataset_id", "normalization_id"]},
      "paga": {
        "groups": np.asarray(pt_info["paga_groups"], dtype=object),
        "connectivities": pt_info["paga_connectivities"],
      },
      "dpt": {key: pt_info[key] for key in ["root", "spearman_with_time", "unreached_cells"]},
    },
  )
  print(f"Writing {args.output_input}: {output_input.shape}", flush=True)
  # socs and stories run in their own environments, with anndata < 0.11: write zarr v2,
  # plain (not nullable) strings, and drop the empty `raw`, which old anndata cannot read
  with ad.settings.override(zarr_write_format=2, allow_write_nullable_strings=False):
    output_input.write_zarr(args.output_input)
  written = zarr.open_group(args.output_input, mode="a")
  for key in list(written.keys()):
    if written[key].attrs.get("encoding-type") == "null":
      del written[key]

# hold out one timepoint as test cells
assert args.test_timepoint in set(adata.obs["timepoint"]), f"unknown timepoint {args.test_timepoint}"
print(f"Holding out timepoint '{args.test_timepoint}' as test cells", flush=True)
is_test = (adata.obs["timepoint"] == args.test_timepoint).to_numpy()
train = adata[~is_test]
test = adata[is_test]


def make(part, obs_columns, uns_part):
  return ad.AnnData(
    layers={"counts": part.layers["counts"], "normalized": part.layers["normalized"]},
    obs=part.obs[obs_columns].rename(columns={"annotation": "label"}),
    var=part.var[["hvg", "hvg_score"]],
    obsm={"X_pca": part.obsm["X_pca"], "spatial": part.obsm["spatial"]},
    uns=uns_part,
  )


ids = {key: uns[key] for key in ["dataset_id", "normalization_id"]}
# train: what a method learns from, labels included
output_train = make(train, ["annotation", "timepoint"], ids)
# test: what a method predicts for, without labels
output_test = make(test, ["timepoint"], ids)
# solution: the test cells with their labels, plus the dataset metadata, for the metrics
output_solution = make(test, ["annotation", "timepoint"], uns)

print(f"train: {output_train.shape}, test: {output_test.shape}", flush=True)
print("Writing output files", flush=True)
output_train.write_zarr(args.output_train)
output_test.write_zarr(args.output_test)
output_solution.write_zarr(args.output_solution)
