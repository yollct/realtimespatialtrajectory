"""stVCR task functions. Supported tasks: celltransition and extrapolation.

stVCR is not pip-installable (no setup.py/pyproject in QiangweiPeng/stVCR); its
src/stvcr/training package is loaded from --param stvcr_repo=<clone> without running
stvcr/__init__ (which imports the plotting stack: plotly, pyvista, ...).

Deviations from the authors' pipeline, chosen for a like-for-like comparison:
  * expression input = the SHARED space (task_common.shared_expression: first n_pcs
    PCs / train max), not stVCR's own autoencoder (X_ae). Same input as STORIES.
  * cells are moved with a deterministic ODE solve (torchdiffeq dopri5, as in training)
    carrying log-weights from the growth net, instead of downstream.evolution_forward,
    which branches/kills cells stochastically and needs a separately trained cell-type
    classifier. Weighted vs branched populations are equal in expectation.

celltransition  train on all timepoints; push the cells of t0 to t1 with the learned ODE,
                then match the pushed cells to the observed t1 cells by exact OT (POT emd;
                source mass = growth weight) on spatial + expression distances, in stVCR's
                aligned frame. Keep the coupling_k largest entries per row. The matrix is
                DERIVED from the dynamics, not native to the model.
extrapolation   train WITHOUT the last timepoint; push the cells of the previous
                observed timepoint forward to t_holdout. Predicts positions and expression.
                The velocity and growth networks take time as an input, so they are
                evaluated past the last time they were trained on.
"""

import copy
import os
import random
import sys
import types

import numpy as np

from common import PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder, cells_at, consecutive_pairs, make_output, topk_rows
from task_common import neighbours_in_time, shared_expression

SUPPORTED = ("celltransition", "extrapolation")
DEFAULT_REPO = os.environ.get("STVCR_REPO", "stVCR")


def _import_stvcr(repo):
    pkg_dir = os.path.join(os.path.abspath(repo), "src", "stvcr")
    if not os.path.isfile(os.path.join(pkg_dir, "training", "train.py")):
        raise FileNotFoundError(f"no src/stvcr/training/train.py under {repo}; "
                                "git clone https://github.com/QiangweiPeng/stVCR")
    for name, sub in (("stvcr", ""), ("stvcr.preprocessing", "preprocessing")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [os.path.join(pkg_dir, sub) if sub else pkg_dir]
            sys.modules[name] = m
    from stvcr.training.train import default_config, train_stvcr
    from stvcr.preprocessing.pp import pp_init
    return train_stvcr, default_config, pp_init


DEFAULTS = dict(n_pcs=20, n_epochs=2000, num_samples=500, use_growth=True, use_alignment=True,
                use_initial_alignment=True, ot_alpha=0.002, down_sampling_number=5000,
                predict_batch=2000, seed=0)


def _seed(seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _device(device):
    import torch
    return torch.device("cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu")


def _train(cells, x_shared, bm, outdir, tag, p, dev, stvcr_repo):
    """Preprocess and train stVCR on cells. Returns its training AnnData, the model and frame.

    stVCR's pre-alignment reads expression from X, so X is the shared expression."""
    import anndata as ad
    import torch
    train_stvcr, default_config, pp_init = _import_stvcr(stvcr_repo)
    train = ad.AnnData(X=np.asarray(x_shared, dtype=np.float64), obs=cells.obs[[TIME_KEY]].copy())
    train.obsm["X_shared"] = train.X.copy()
    train.obsm["spatial"] = np.asarray(cells.obsm[SPATIAL_KEY], dtype=np.float64).copy()
    with bm.phase("preprocess"):
        # centring per timepoint, rigid-invariant OT pre-alignment, global spatial rescale
        pp_init(train, spatial_key="spatial", gene_redunction_key="X_shared", time_key=TIME_KEY,
                use_initial_alignment=p["use_initial_alignment"], alpha=p["ot_alpha"],
                down_sampling_number=p["down_sampling_number"], normlize_spatial_coordinate=True)
    cfg = copy.deepcopy(default_config)
    cfg.update(n_epochs=p["n_epochs"], num_samples=p["num_samples"])
    model_path = os.path.join(outdir, f"stvcr_{tag}_model.pt")
    rigid_path = os.path.join(outdir, f"stvcr_{tag}_rigid.pt")
    os.makedirs(outdir, exist_ok=True)
    with bm.phase("fit"):
        train_stvcr(train, model_path, rigid_path, config=cfg, use_growth=p["use_growth"],
                    use_alignment=p["use_alignment"], device=dev)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.eval()
    return train, model, float(train.uns["spatial_scale_factor"]), float(train.obs[TIME_KEY].min())


def _push(model, z0, t_from, t_to, batch):
    """Integrate the cells z0 (aligned position, expression) from t_from to t_to (model time).

    Returns the end states and the log growth weights."""
    import torch
    from torchdiffeq import odeint
    t_span = torch.tensor([t_from, t_to], dtype=torch.float32)
    zs, logws = [], []
    for b in range(0, len(z0), batch):
        z = torch.tensor(z0[b:b + batch], dtype=torch.float32)
        lw = torch.zeros(z.shape[0], 1)
        z_t, lw_t = odeint(model, (z, lw), t_span, atol=1e-5, rtol=1e-5, method="dopri5")
        zs.append(z_t[-1].detach().numpy())
        logws.append(lw_t[-1].detach().numpy().ravel())
    return np.vstack(zs), np.concatenate(logws)


def celltransition(adata, bm, outdir, device="auto", stvcr_repo=DEFAULT_REPO, coupling_k=50,
                   expression_weight=0.5, **kw):
    """Returns (out, coupling, t_next) for common.finish_output."""
    import ot

    p = {**DEFAULTS, **kw}
    _seed(p["seed"])
    dev = _device(device)
    n_pcs = min(p["n_pcs"], adata.obsm[PCA_KEY].shape[1])
    x_shared, scale = shared_expression(adata, n_pcs, np.ones(adata.n_obs, bool))
    train, model, spatial_scale, t_origin = _train(adata, x_shared, bm, outdir, "celltransition", p, dev, stvcr_repo)

    sd = train.obsm["X_spatial_aligned"].shape[1]
    z_obs = np.hstack([train.obsm["X_spatial_aligned"], train.obsm["X_gene_input"]])
    builder = CouplingBuilder(adata)
    growth, kept = np.full(adata.n_obs, np.nan), np.full(adata.n_obs, np.nan)
    pairs = {}
    with bm.phase("predict"):
        for t0, t1 in consecutive_pairs(adata):
            src, tgt = cells_at(adata, t0), cells_at(adata, t1)
            z_end, logw = _push(model, z_obs[src], t0 - t_origin, t1 - t_origin, p["predict_batch"])
            w = np.exp(logw - logw.max()) if p["use_growth"] else np.ones_like(logw)
            cost = ((1 - expression_weight) * ot.dist(z_end[:, :sd], z_obs[tgt, :sd])
                    + expression_weight * ot.dist(z_end[:, sd:], z_obs[tgt, sd:]))
            plan = ot.emd(w / w.sum(), np.full(len(tgt), 1.0 / len(tgt)), cost / cost.max(),
                          numItermax=10_000_000)
            block, kept[src] = topk_rows(plan, coupling_k)
            builder.add(src, tgt, block, t1)
            growth[src] = np.exp(logw)
            pairs[f"{t0:g}->{t1:g}"] = {"n_t0": len(src), "n_t1": len(tgt),
                                        "mean_growth": float(np.exp(logw).mean())}
            print(f"[stvcr] {t0:g}->{t1:g}: {pairs[f'{t0:g}->{t1:g}']}", flush=True)

    out = make_output(adata, "stvcr")
    out.obs["stvcr_growth"], out.obs["coupling_mass_kept"] = growth, kept
    out.uns["stvcr"] = {"params": {**p, "n_pcs": n_pcs, "coupling_k": coupling_k,
                                   "expression_weight": expression_weight, "device": str(dev)},
                        "pairs": pairs, "scale": scale, "spatial_scale": spatial_scale}
    bm.record(n_epochs=float(p["n_epochs"]))
    return out, builder.build(), builder.t_next


def extrapolation(adata, bm, outdir, t_holdout, device="auto", stvcr_repo=DEFAULT_REPO, **kw):
    """Train without t_holdout, predict it from the previous observed timepoint."""
    p = {**DEFAULTS, **kw}
    _seed(p["seed"])
    dev = _device(device)
    n_pcs = min(p["n_pcs"], adata.obsm[PCA_KEY].shape[1])
    times = adata.obs[TIME_KEY].to_numpy()
    train_mask = ~np.isclose(times, t_holdout)
    x_shared, scale = shared_expression(adata, n_pcs, train_mask)
    t_prev, t_next = neighbours_in_time(adata, t_holdout)

    train, model, spatial_scale, t_origin = _train(adata[train_mask], x_shared[train_mask], bm, outdir,
                                            f"extrap_{t_holdout:g}", p, dev, stvcr_repo)
    with bm.phase("predict"):
        src = cells_at(train, t_prev)
        z0 = np.hstack([train.obsm["X_spatial_aligned"][src], train.obsm["X_gene_input"][src]])
        z_end, logw = _push(model, z0, t_prev - t_origin, t_holdout - t_origin, p["predict_batch"])
    sd = train.obsm["X_spatial_aligned"].shape[1]
    w = np.exp(logw - logw.max()) if p["use_growth"] else np.ones_like(logw)
    bm.record(t_holdout=float(t_holdout), n_epochs=float(p["n_epochs"]))
    meta = {"method": "stvcr", "t_holdout": float(t_holdout), "t_source": t_prev, "t_next": t_next,
            "n_pcs": n_pcs, "scale": scale, "spatial": True, "spatial_scale": spatial_scale,
            "spatial_frame": "stVCR aligned frame of the first training timepoint, divided by spatial_scale",
            "device": str(dev), "params": {**p, "stvcr_repo": os.path.abspath(stvcr_repo)},
            "mean_growth_factor": float(np.exp(logw).mean())}
    return {"X_pred": z_end[:, sd:], "xy_pred": z_end[:, :sd] * spatial_scale,
            "weights": w / w.sum(), "source_obs": train.obs_names[src].to_numpy(dtype=str)}, meta
