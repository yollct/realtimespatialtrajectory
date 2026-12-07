#!/usr/bin/env python
"""Run STORIES (Huizing, Peyré & Cantini 2024) on all timepoints jointly.

STORIES learns one potential J over expression space. Cells move along -grad J,
and the model is trained so that cells at t, pushed forward by t1 - t0, match
the cells observed at t1 under a Fused Gromov-Wasserstein loss, which brings in
space. Unlike SOCS, it does not use cell-type or structure labels.

Method-specific preprocessing follows the authors' vignettes (axolotl, MOSTA
midbrain): the first --n-pcs PCs divided by their global max, and coordinates
centred and divided by their per-axis std within each timepoint.

Input: a prepare_mosta.py file. Output: the shared contract in common.py, plus
    obs['stories_potential']   J per cell. Cells flow downhill, so later
                               states should have lower potential
    obsm['stories_velocity']   -grad J, in the scaled PC space
    obsm['stories_X_pred']     each cell pushed forward to the next timepoint
                               (NaN for the last), in the same space
    obsm['stories_X']          the scaled PCs the model was trained on
    uns['stories']             parameters, losses, best step, JAX backend
    <output stem>_ckpt/        orbax checkpoint of the best parameters

obsp['coupling'] has no STORIES counterpart. It is built here: each cell's
prediction is spread evenly over its --coupling-k nearest observed cells at the
next timepoint, in the scaled PC space.

JAX uses the GPU when it finds one (e.g. sbatch -p shared-gpu --gres=gpu:a40:1).

Example:
    python run_stories.py --input ../output/mosta_brain_3k/input.h5ad \
        --output ../output/mosta_brain_3k/stories.h5ad
"""

import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_utils import Benchmark  # noqa: E402
from common import (PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder, cells_at,  # noqa: E402
                    consecutive_pairs, describe, finish_output, knn_rows, load_prepared,
                    make_output, sibling_path)

OMICS_KEY = "stories_X"
SPACE_KEY = "stories_space"


def scale_space_per_timepoint(adata):
    """Centre and divide by the per-axis std within each timepoint (vignette step)."""
    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float64).copy()
    for t in adata.obs[TIME_KEY].unique():
        m = (adata.obs[TIME_KEY] == t).to_numpy()
        xy[m] -= xy[m].mean(axis=0)
        xy[m] /= np.maximum(xy[m].std(axis=0), 1e-12)
    return xy


def prepare_checkpoint_dir(path):
    """STORIES erases the checkpoint directory before training. Refuse a path that
    holds anything other than an earlier STORIES checkpoint."""
    path = os.path.abspath(path)
    if os.path.isdir(path) and set(os.listdir(path)) - {"checkpoints"}:
        raise SystemExit(f"--checkpoint-dir {path} is not empty and is not a STORIES checkpoint; "
                         "STORIES would erase it. Choose another path.")
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="prepared .h5ad (prepare_mosta.py)")
    p.add_argument("--output", required=True, help="output .h5ad")
    p.add_argument("--resources", default=None, help="resources JSON (default: <output stem>_resources.json)")
    p.add_argument("--transitions", default=None, help="transition table (default: <output stem>_transitions.csv)")
    p.add_argument("--checkpoint-dir", default=None, help="model checkpoint (default: <output stem>_ckpt)")

    g = p.add_argument_group("STORIES (defaults follow the authors' vignettes)")
    g.add_argument("--n-pcs", type=int, default=20, help="PCs of obsm['X_pca'] used (default: %(default)s)")
    g.add_argument("--quadratic-weight", type=float, default=1e-3,
                   help="weight of the spatial (Gromov) term, in (0, 1) (default: %(default)s)")
    g.add_argument("--no-quadratic", action="store_true",
                   help="drop the spatial term: plain Wasserstein, an expression-only baseline")
    g.add_argument("--epsilon", type=float, default=0.01, help="relative entropic regularisation (default: %(default)s)")
    g.add_argument("--lr", type=float, default=1e-2, help="AdamW learning rate, cosine-decayed over --max-iter")
    g.add_argument("--max-iter", type=int, default=10_000)
    g.add_argument("--batch-size", type=int, default=1_000, help="cells sampled per timepoint per step")
    g.add_argument("--train-val-split", type=float, default=0.75)
    g.add_argument("--patience", type=int, default=150, help="early stopping, in validation steps")
    g.add_argument("--min-delta", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("run")
    g.add_argument("--coupling-k", type=int, default=50,
                   help="nearest observed cells each prediction is spread over (default: %(default)s)")
    g.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto",
                   help="auto: GPU if this job can see one, else CPU (default: %(default)s)")
    args = p.parse_args()

    # JAX 0.4.26 with the CUDA plugin aborts on a node without a GPU instead of
    # falling back, so the platform must be chosen before jax is imported.
    if "JAX_PLATFORMS" not in os.environ:
        gpu_visible = os.path.exists("/dev/nvidia0") and os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        use_gpu = args.device == "gpu" or (args.device == "auto" and gpu_visible)
        os.environ["JAX_PLATFORMS"] = "cuda" if use_gpu else "cpu"
    # JAX grabs 75% of the GPU up front by default, which would make peak_gpu_mb in
    # the resources JSON a constant instead of the method's actual use.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import optax
    import stories
    import stories.tools

    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")
    ckpt = prepare_checkpoint_dir(args.checkpoint_dir or sibling_path(args.output, "_ckpt"))

    with Benchmark("stories") as bm:
        with bm.phase("load"):
            adata = load_prepared(args.input)
        describe(adata)
        bm.set_dataset_size(adata)

        n_pcs = min(args.n_pcs, adata.obsm[PCA_KEY].shape[1])
        x = np.asarray(adata.obsm[PCA_KEY][:, :n_pcs], dtype=np.float64)
        adata.obsm[OMICS_KEY] = x / x.max()
        adata.obsm[SPACE_KEY] = scale_space_per_timepoint(adata)

        model = stories.SpaceTime(quadratic=not args.no_quadratic,
                                  quadratic_weight=args.quadratic_weight, epsilon=args.epsilon)
        optimizer = optax.adamw(optax.cosine_decay_schedule(args.lr, args.max_iter))

        with bm.phase("fit"):
            model.fit(adata=adata, time_key=TIME_KEY, omics_key=OMICS_KEY, space_key=SPACE_KEY,
                      optimizer=optimizer, max_iter=args.max_iter, batch_size=args.batch_size,
                      train_val_split=args.train_val_split, min_delta=args.min_delta,
                      patience=args.patience, checkpoint_manager=ckpt,
                      key=jax.random.PRNGKey(args.seed))
            n_iter = max(model.train_it + model.val_it)
            print(f"[stories] stopped after {n_iter} iterations, best step {model.best_step}")

        with bm.phase("predict"):
            stories.tools.compute_potential(adata, model, OMICS_KEY, key_added="stories_potential")
            stories.tools.compute_velocity(adata, model, OMICS_KEY, key_added="stories_velocity")

            x_pred = np.full(adata.obsm[OMICS_KEY].shape, np.nan)
            builder = CouplingBuilder(adata)
            for t0, t1 in consecutive_pairs(adata):
                src, tgt = cells_at(adata, t0), cells_at(adata, t1)
                # transform() splits into n // batch_size batches, so batch_size must be <= n.
                x_pred[src] = model.transform(adata[src], OMICS_KEY, tau=float(t1 - t0),
                                              batch_size=min(args.batch_size, len(src)),
                                              key=jax.random.PRNGKey(args.seed))
                builder.add(src, tgt, knn_rows(x_pred[src], adata.obsm[OMICS_KEY][tgt],
                                               args.coupling_k), t1)
                print(f"[stories] E{t0:g}->E{t1:g}: pushed {len(src)} cells forward by {t1 - t0:g}")

        out = make_output(adata, "stories")
        out.obs["stories_potential"] = adata.obs["stories_potential"].to_numpy()
        out.obsm["stories_velocity"] = np.asarray(adata.obsm["stories_velocity"])
        out.obsm["stories_X_pred"] = x_pred
        out.obsm["stories_X"] = adata.obsm[OMICS_KEY]
        out.uns["stories"] = {
            "params": {k: v for k, v in vars(args).items()
                       if k not in ("input", "output", "resources", "transitions")}
                      | {"n_pcs_used": n_pcs, "checkpoint_dir": ckpt},
            "jax_backend": jax.default_backend(),
            "n_iter": int(n_iter),
            "best_step": int(model.best_step),
            "train_it": np.asarray(model.train_it), "train_loss": np.asarray(model.train_losses, dtype=float),
            "val_it": np.asarray(model.val_it), "val_loss": np.asarray(model.val_losses, dtype=float),
        }
        bm.record(n_iter=float(n_iter), best_step=float(model.best_step),
                  quadratic_weight=args.quadratic_weight, epsilon=args.epsilon)
        finish_output(out, builder.build(), builder.t_next, bm, args.output,
                      args.resources, args.transitions)


if __name__ == "__main__":
    main()
