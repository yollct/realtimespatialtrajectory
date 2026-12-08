"""Predict the descendants of every cell with STORIES (Huizing, Peyre & Cantini 2024).

STORIES learns one potential over the expression space. Cells move down its gradient, and the
model is trained so that cells at one timepoint, pushed forward in time, match the cells
observed at the next timepoint under a fused Gromov-Wasserstein loss, which brings in the
spatial coordinates. It uses no cell type labels.

STORIES predicts where a cell is at the next timepoint, not which cell it becomes. The
coupling is built from that prediction: row i spreads cell i evenly over the --coupling_k
observed cells of the next timepoint nearest to its predicted state.

It needs its own environment (stories-jax, JAX 0.4.26), not the one of this repository, and
a GPU in practice: on a CPU, one training step takes seconds.
"""

import argparse
import os
import shutil
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp
import sklearn.neighbors

METHOD_ID = "stories"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", default="output/python/input.anndata.zarr")
parser.add_argument("--output", default=f"output/python/{METHOD_ID}/prediction.anndata.zarr")
parser.add_argument(
  "--checkpoint_dir",
  default=f"output/python/{METHOD_ID}_checkpoint",
  help="Where STORIES saves its best model. It erases the directory first.",
)
parser.add_argument("--n_pcs", type=int, default=20, help="Number of PCs of `X_pca` used as expression.")
parser.add_argument("--quadratic_weight", type=float, default=1e-3, help="Weight of the spatial term, in (0, 1).")
parser.add_argument("--epsilon", type=float, default=0.01, help="Relative entropic regularization.")
parser.add_argument("--lr", type=float, default=1e-2, help="AdamW learning rate, cosine-decayed over --max_iter.")
parser.add_argument("--max_iter", type=int, default=10000)
parser.add_argument("--batch_size", type=int, default=1000, help="Cells sampled per timepoint per step.")
parser.add_argument("--train_val_split", type=float, default=0.75)
parser.add_argument("--patience", type=int, default=150, help="Early stopping, in validation steps.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--coupling_k", type=int, default=50, help="Observed cells each prediction is spread over.")
parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
args = parser.parse_args()

# JAX 0.4.26 with the CUDA plugin aborts on a node without a GPU instead of falling back, so
# the platform has to be chosen before jax is imported
if "JAX_PLATFORMS" not in os.environ:
  gpu_visible = os.path.exists("/dev/nvidia0") and os.environ.get("CUDA_VISIBLE_DEVICES") != ""
  use_gpu = args.device == "gpu" or (args.device == "auto" and gpu_visible)
  os.environ["JAX_PLATFORMS"] = "cuda" if use_gpu else "cpu"

# this script is called stories.py, so without this `import stories` would import the script itself
# instead of the STORIES package: python puts the directory of the script first on sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path = [path for path in sys.path if os.path.abspath(path or ".") != script_dir]

import jax  # noqa: E402
import optax  # noqa: E402
import stories  # noqa: E402
import stories.tools  # noqa: E402

print("Reading input file", flush=True)
adata = ad.read_zarr(args.input)
missing = [key for key in ["time"] if key not in adata.obs] + [
  key for key in ["spatial", "X_pca"] if key not in adata.obsm
]
if missing:
  sys.exit(f"{args.input} lacks {', '.join(missing)}")
time = adata.obs["time"].to_numpy(dtype=float)
times = np.sort(np.unique(time))
if len(times) < 2:
  sys.exit(f"Need at least two timepoints, got {times}")

print("Preparing expression and space", flush=True)
# as in the authors' vignettes: the first PCs divided by their global maximum, and the
# coordinates centered and divided by their standard deviation, per timepoint
n_pcs = min(args.n_pcs, adata.obsm["X_pca"].shape[1])
x = np.asarray(adata.obsm["X_pca"][:, :n_pcs], dtype=np.float64)
adata.obsm["stories_expr"] = x / x.max()
space = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
for t in times:
  is_t = time == t
  space[is_t] -= space[is_t].mean(axis=0)
  space[is_t] /= np.maximum(space[is_t].std(axis=0), 1e-12)
adata.obsm["stories_space"] = space

# STORIES erases its checkpoint directory before training: refuse to point it at anything else
checkpoint_dir = os.path.abspath(args.checkpoint_dir)
if os.path.isdir(checkpoint_dir) and set(os.listdir(checkpoint_dir)) - {"checkpoints"}:
  sys.exit(f"{checkpoint_dir} is not empty and is not a STORIES checkpoint, STORIES would erase it")
shutil.rmtree(checkpoint_dir, ignore_errors=True)
os.makedirs(os.path.dirname(checkpoint_dir), exist_ok=True)

print(f"Training model on {jax.default_backend()}", flush=True)
model = stories.SpaceTime(quadratic=True, quadratic_weight=args.quadratic_weight, epsilon=args.epsilon)
optimizer = optax.adamw(optax.cosine_decay_schedule(args.lr, args.max_iter))
model.fit(
  adata=adata,
  time_key="time",
  omics_key="stories_expr",
  space_key="stories_space",
  optimizer=optimizer,
  max_iter=args.max_iter,
  batch_size=args.batch_size,
  train_val_split=args.train_val_split,
  patience=args.patience,
  checkpoint_manager=checkpoint_dir,
  key=jax.random.PRNGKey(args.seed),
)

print("Generating predictions", flush=True)
stories.tools.compute_potential(adata, model, "stories_expr", key_added="stories_potential")
rows, cols, vals = [], [], []
t_next = np.full(adata.n_obs, np.nan)
for t0, t1 in zip(times[:-1], times[1:]):
  source = np.flatnonzero(time == t0)
  target = np.flatnonzero(time == t1)
  # transform() splits the cells into n // batch_size batches, so batch_size must be <= n
  x_pred = model.transform(
    adata[source],
    "stories_expr",
    tau=float(t1 - t0),
    batch_size=min(args.batch_size, len(source)),
    key=jax.random.PRNGKey(args.seed),
  )
  # spread each prediction evenly over the k nearest observed cells at the next timepoint
  k = min(args.coupling_k, len(target))
  neighbors = sklearn.neighbors.NearestNeighbors(n_neighbors=k).fit(adata.obsm["stories_expr"][target])
  _, nearest = neighbors.kneighbors(np.asarray(x_pred))
  rows.append(np.repeat(source, k))
  cols.append(target[nearest.ravel()])
  vals.append(np.full(len(source) * k, 1.0 / k))
  t_next[source] = t1
  print(f"Pushed {len(source)} cells from time {t0:g} to {t1:g}", flush=True)

print("Writing output file", flush=True)
coupling = sp.csr_matrix(
  (np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
  shape=(adata.n_obs, adata.n_obs),
)
output = ad.AnnData(
  obs={"t_next": t_next, "stories_potential": adata.obs["stories_potential"].to_numpy()},
  obsp={"coupling": coupling},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": METHOD_ID,
  },
)
output.obs_names = adata.obs_names
output.write_zarr(args.output)
