"""Split the Stereo-seq mouse embryo atlas into train, test and solution files.

The dataset (520,815 cells x 23,761 genes, E9.5 to E16.5) is too large to load whole, so
this reads a stratified subsample of cells per timepoint straight from the zarr store.
Cells of one timepoint are held out as test cells. The test file has no labels: those are
only in the solution file, which methods never see.

Input slots used: X (log-normalized), layers["count"], obs["annotation"],
obs["timepoint"], obsm["spatial"].
"""

import argparse

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from anndata.io import read_elem, sparse_dataset
from sklearn.decomposition import PCA

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", default="data/stereoseq_mouseembryo_anndata.zarr")
parser.add_argument("--output_train", default="output/python/train.anndata.zarr")
parser.add_argument("--output_test", default="output/python/test.anndata.zarr")
parser.add_argument("--output_solution", default="output/python/solution.anndata.zarr")
parser.add_argument(
  "--output_input",
  default=None,
  help="Optional: all kept cells in one file with a numeric obs['time'], for the trajectory methods",
)
parser.add_argument("--test_timepoint", default="E12.5", help="timepoint held out as test cells")
parser.add_argument("--cells_per_timepoint", type=int, default=1000, help="0 keeps all cells")
parser.add_argument("--n_hvg", type=int, default=2000)
parser.add_argument("--n_pcs", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

print("Reading metadata", flush=True)
store = zarr.open_group(args.input, mode="r")
obs = read_elem(store["obs"])
var = read_elem(store["var"])
obs["timepoint"] = obs["timepoint"].astype(str)
obs["annotation"] = obs["annotation"].astype(str)

# stratified subsample: the same number of cells from every timepoint
rng = np.random.default_rng(args.seed)
idx = []
for _, positions in obs.groupby("timepoint", observed=True).indices.items():
  n = len(positions) if args.cells_per_timepoint == 0 else min(args.cells_per_timepoint, len(positions))
  idx.append(rng.choice(positions, size=n, replace=False))
idx = np.sort(np.concatenate(idx))
print(f"Keeping {len(idx)} of {obs.shape[0]} cells", flush=True)

# read only the selected rows of the sparse matrices
print("Reading expression of the selected cells", flush=True)
normalized = sparse_dataset(store["X"])[idx].astype(np.float32)
counts = sparse_dataset(store["layers"]["count"])[idx].astype(np.int32)
spatial = store["obsm"]["spatial"][:][idx]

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
  "dataset_id": "stereoseq_mouseembryo",
  "dataset_name": "Stereo-seq mouse embryo atlas",
  "dataset_url": "https://db.cngb.org/stomics/mosta/",
  "dataset_reference": "10.1016/j.cell.2022.04.003",
  "dataset_summary": "Stereo-seq spatial transcriptomics of mouse embryos from E9.5 to E16.5.",
  "dataset_description": (
    f"MOSTA Stereo-seq mouse embryo atlas, all stages, subsampled to {len(idx)} cells "
    f"({args.cells_per_timepoint or 'all'} per timepoint)."
  ),
  "dataset_organism": "mus_musculus",
  "normalization_id": "log_normalized",
}

if args.output_input:
  # the trajectory methods (socs, stories) map every timepoint onto the next one
  output_input = ad.AnnData(
    layers={"counts": adata.layers["counts"], "normalized": adata.layers["normalized"]},
    obs=pd.DataFrame(
      {
        "time": adata.obs["timepoint"].str.lstrip("E").astype(float).to_numpy(),
        "label": pd.Categorical(adata.obs["annotation"]),
      },
      index=pd.Index(adata.obs_names, dtype=object),
    ),
    var=adata.var[["hvg", "hvg_score"]],
    obsm={"X_pca": adata.obsm["X_pca"], "spatial": adata.obsm["spatial"]},
    uns={key: uns[key] for key in ["dataset_id", "normalization_id"]},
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
