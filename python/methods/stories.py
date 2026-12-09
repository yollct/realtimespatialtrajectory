"""STORIES task functions. Supported tasks: celltransition and extrapolation.

celltransition train on all timepoints, then build the cell x cell matrix, by one of two modes:
               mode="cellrank" (default, the STORIES way): velocity = -grad J
                 (stories.tools.compute_velocity), then CellRank VelocityKernel on
                 (stories_X, stories_velocity), as in stories.tools.plot_velocity.
                 The kNN graph is built per consecutive pair on the cells of t0 and t1
                 together; the t0 -> t1 block is kept and rows renormalised.
                 obs['coupling_mass_kept'] = share of a row's CellRank mass that fell on
                 t1 cells (the rest went to t0 neighbours); rows with 0 mass on t1 stay
                 empty and are counted in uns['stories']['pairs'].
               mode="knn_pred": push each cell forward by t1 - t0 with model.transform
                 and spread it over its k nearest observed t1 cells (run_stories.py).
               Either way the matrix is DERIVED, not native to the model.
extrapolation  train WITHOUT the last timepoint; push the cells of the previous
               observed timepoint forward by tau = t_holdout - t_prev.
               STORIES moves cells in expression space only: there is no spatial
               prediction (xy_pred is absent). Its potential does not depend on time,
               so predicting past the last training timepoint uses the same dynamics.
"""

import os
import shutil

import numpy as np

from common import (PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder, cells_at,
                    consecutive_pairs, knn_rows, make_output)
from task_common import neighbours_in_time, shared_expression

SUPPORTED = ("celltransition", "extrapolation")


def _setup_jax(device):
    if "JAX_PLATFORMS" not in os.environ:
        gpu = os.path.exists("/dev/nvidia0") and os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        os.environ["JAX_PLATFORMS"] = "cuda" if (device == "gpu" or (device == "auto" and gpu)) else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _scale_space(adata):
    """Centre and divide by per-axis std within each timepoint (vignette step)."""
    xy = np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float64).copy()
    for t in adata.obs[TIME_KEY].unique():
        m = (adata.obs[TIME_KEY] == t).to_numpy()
        xy[m] -= xy[m].mean(axis=0)
        xy[m] /= np.maximum(xy[m].std(axis=0), 1e-12)
    return xy


def _fit(train, ckpt, n_pcs, quadratic_weight, no_quadratic, epsilon, lr, max_iter,
         batch_size, train_val_split, patience, min_delta, seed, scale):
    """Train one SpaceTime model on train (an AnnData). Returns the model."""
    import jax
    import optax
    import stories

    train.obsm["stories_X"] = np.asarray(train.obsm[PCA_KEY][:, :n_pcs], dtype=np.float64) / scale
    train.obsm["stories_space"] = _scale_space(train)
    if os.path.exists(ckpt):
        shutil.rmtree(ckpt)
    os.makedirs(os.path.dirname(os.path.abspath(ckpt)), exist_ok=True)
    model = stories.SpaceTime(quadratic=not no_quadratic, quadratic_weight=quadratic_weight,
                              epsilon=epsilon)
    model.fit(adata=train, time_key=TIME_KEY, omics_key="stories_X", space_key="stories_space",
              optimizer=optax.adamw(optax.cosine_decay_schedule(lr, max_iter)), max_iter=max_iter,
              batch_size=batch_size, train_val_split=train_val_split, min_delta=min_delta,
              patience=patience, checkpoint_manager=os.path.abspath(ckpt),
              key=jax.random.PRNGKey(seed))
    return model


def _transform(model, ad_src, tau, batch_size, seed):
    import jax
    return model.transform(ad_src, "stories_X", tau=float(tau),
                           batch_size=min(batch_size, ad_src.n_obs), key=jax.random.PRNGKey(seed))


DEFAULTS = dict(n_pcs=20, quadratic_weight=1e-3, no_quadratic=False, epsilon=0.01, lr=1e-2,
                max_iter=10_000, batch_size=1_000, train_val_split=0.75, patience=150,
                min_delta=0.0, seed=0)


def _cellrank_block(adata, src, tgt, n_neighbors, seed):
    """CellRank VelocityKernel on t0+t1 cells; returns (t0 x t1 block, mass on t1 per row)."""
    import cellrank as cr
    import scanpy as sc
    import scipy.sparse as sp
    idx = np.concatenate([src, tgt])
    sub = adata[idx].copy()
    sc.pp.neighbors(sub, use_rep="stories_X", n_neighbors=n_neighbors, random_state=seed)
    vk = cr.kernels.VelocityKernel(sub, attr="obsm", xkey="stories_X", vkey="stories_velocity")
    vk.compute_transition_matrix(backend="threading", show_progress_bar=False)
    T = sp.csr_matrix(vk.transition_matrix)
    block = T[: len(src)][:, len(src):].tocsr()
    mass = np.asarray(block.sum(axis=1)).ravel()
    inv = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
    return sp.diags(inv) @ block, mass


def celltransition(adata, bm, outdir, device="auto", mode="cellrank", coupling_k=50,
                   n_neighbors=30, **kw):
    """Returns (out, coupling, t_next) for common.finish_output."""
    _setup_jax(device)
    import jax
    import stories.tools
    if mode not in ("cellrank", "knn_pred"):
        raise SystemExit(f"mode must be cellrank or knn_pred, got {mode}")
    p = {**DEFAULTS, **kw}
    n_pcs = min(p["n_pcs"], adata.obsm[PCA_KEY].shape[1])
    p["n_pcs"] = n_pcs
    _, scale = shared_expression(adata, n_pcs, np.ones(adata.n_obs, bool))
    with bm.phase("fit"):
        model = _fit(adata, os.path.join(outdir, "stories_celltransition_ckpt"), scale=scale, **p)
    kept = np.full(adata.n_obs, np.nan)
    pairs = {}
    with bm.phase("predict"):
        stories.tools.compute_potential(adata, model, "stories_X", key_added="stories_potential")
        stories.tools.compute_velocity(adata, model, "stories_X", key_added="stories_velocity")
        x_pred = np.full(adata.obsm["stories_X"].shape, np.nan)
        builder = CouplingBuilder(adata)
        for t0, t1 in consecutive_pairs(adata):
            src, tgt = cells_at(adata, t0), cells_at(adata, t1)
            x_pred[src] = _transform(model, adata[src], t1 - t0, p["batch_size"], p["seed"])
            if mode == "cellrank":
                block, kept[src] = _cellrank_block(adata, src, tgt, n_neighbors, p["seed"])
            else:
                block = knn_rows(x_pred[src], adata.obsm["stories_X"][tgt], coupling_k)
                kept[src] = 1.0
            builder.add(src, tgt, block, t1)
            pairs[f"{t0:g}->{t1:g}"] = {"median_mass_to_t1": float(np.median(kept[src])),
                                        "rows_without_t1_mass": int((kept[src] == 0).sum())}
            print(f"[stories/{mode}] {t0:g}->{t1:g}: {pairs[f'{t0:g}->{t1:g}']}")
    out = make_output(adata, "stories")
    out.obs["stories_potential"] = adata.obs["stories_potential"].to_numpy()
    out.obsm["stories_velocity"] = np.asarray(adata.obsm["stories_velocity"])
    out.obsm["stories_X_pred"] = x_pred
    out.obs["coupling_mass_kept"] = kept
    out.uns["stories"] = {"params": {**p, "mode": mode, "coupling_k": coupling_k,
                                     "n_neighbors": n_neighbors, "device": device},
                          "pairs": pairs, "jax_backend": jax.default_backend(),
                          "best_step": int(model.best_step)}
    bm.record(best_step=float(model.best_step))
    return out, builder.build(), builder.t_next


def extrapolation(adata, bm, outdir, t_holdout, device="auto", **kw):
    """Train without t_holdout, predict it from the previous observed timepoint."""
    _setup_jax(device)
    import jax
    p = {**DEFAULTS, **kw}
    n_pcs = min(p["n_pcs"], adata.obsm[PCA_KEY].shape[1])
    p["n_pcs"] = n_pcs
    times = adata.obs[TIME_KEY].to_numpy()
    train_mask = ~np.isclose(times, t_holdout)
    _, scale = shared_expression(adata, n_pcs, train_mask)
    t_prev, t_next = neighbours_in_time(adata, t_holdout)

    train = adata[train_mask].copy()
    with bm.phase("fit"):
        model = _fit(train, os.path.join(outdir, f"stories_extrap_{t_holdout:g}_ckpt"), scale=scale, **p)
    with bm.phase("predict"):
        src = cells_at(train, t_prev)
        x_pred = _transform(model, train[src], t_holdout - t_prev, p["batch_size"], p["seed"])
    bm.record(best_step=float(model.best_step), t_holdout=float(t_holdout))
    meta = {"method": "stories", "t_holdout": float(t_holdout), "t_source": t_prev, "t_next": t_next,
            "n_pcs": n_pcs, "scale": scale, "spatial": False, "jax_backend": jax.default_backend(),
            "best_step": int(model.best_step), "params": {**p, "device": device}}
    return {"X_pred": x_pred, "source_obs": train.obs_names[src].to_numpy(dtype=str)}, meta