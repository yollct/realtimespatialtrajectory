"""SOCS task functions. Supported task: celltransition (native transport map).

SOCS maps between two observed timepoints and has no dynamics to run forward, so it cannot
predict an unobserved last timepoint: there is deliberately no extrapolation() here.
"""

import os
import sys
import time
import types

import numpy as np

from common import (PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder, cells_at,
                    consecutive_pairs, make_output, topk_rows)

SUPPORTED = ("celltransition",)
DEFAULT_REPO = os.environ.get("SOCS_REPO", "tools/SOCS")


def import_socs_model(repo):
    """SOCSModel from a clone of algo-bio-lab/SOCS, without socs/__init__ (see run_socs.py)."""
    pkg_dir = os.path.join(os.path.abspath(repo), "socs")
    if not os.path.isfile(os.path.join(pkg_dir, "ot", "socs_model.py")):
        raise FileNotFoundError(f"no socs/ot/socs_model.py under {repo}; "
                                "git clone https://github.com/algo-bio-lab/SOCS")
    if "socs" not in sys.modules:
        pkg = types.ModuleType("socs")
        pkg.__path__ = [pkg_dir]
        sys.modules["socs"] = pkg
    from socs.ot.socs_model import SOCSModel
    return SOCSModel


def hill1(rows):
    p = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return np.exp(h)


def celltransition(adata, bm, socs_repo=DEFAULT_REPO, n_pcs=50, struct_key="none", struct_excl=(),
             alpha=0.5, epsilon=0.01, rho1=100.0, rho2=100.0, max_iters=1000,
             solver="fugw_cpu", coupling_k=50, max_cells=20000, threads=None, device=None):
    """One SOCS map per consecutive pair. Same defaults as run_socs.py.

    device is accepted for a uniform CLI but not used: SOCS's device is set by solver
    (fugw_cpu / fugw_gpu; the latter is a different solver that ignores rho2).

    Returns (out, coupling, t_next) for common.finish_output.
    """
    import torch
    torch.set_num_threads(threads or len(os.sched_getaffinity(0)))
    SOCSModel = import_socs_model(socs_repo)

    sizes = adata.obs.groupby(TIME_KEY).size()
    if (sizes > max_cells).any():
        raise SystemExit(f"timepoints larger than max_cells={max_cells}: {dict(sizes[sizes > max_cells])}")

    n_pcs = min(n_pcs, adata.obsm[PCA_KEY].shape[1])
    adata.obsm["_socs_expr"] = np.ascontiguousarray(adata.obsm[PCA_KEY][:, :n_pcs], dtype=np.float64)
    adata.obs["_socs_struct"] = "all" if str(struct_key).lower() == "none" else adata.obs[struct_key].astype(str)

    model = SOCSModel(adata, time_key=TIME_KEY, spatial_key=SPATIAL_KEY,
                      expr_key="_socs_expr", struct_key="_socs_struct")
    builder = CouplingBuilder(adata)
    row_mass, hill, kept = (np.full(adata.n_obs, np.nan) for _ in range(3))
    pairs = {}
    with bm.phase("fit"):
        for t0, t1 in consecutive_pairs(adata):
            src, tgt = cells_at(adata, t0), cells_at(adata, t1)
            t_start = time.perf_counter()
            tmap = np.asarray(model.infer_map(t0, t1, alpha=alpha, epsilon=epsilon, rho1=rho1,
                                              rho2=rho2, max_iters=max_iters,
                                              struct_excl=list(struct_excl), method=solver),
                              dtype=np.float64)
            if tmap.shape != (len(src), len(tgt)) or not np.isfinite(tmap).all():
                raise RuntimeError(f"{t0}->{t1}: non-finite SOCS map; try a larger epsilon")
            row_mass[src] = tmap.sum(axis=1) * len(src)
            hill[src] = hill1(tmap)
            block, kept[src] = topk_rows(tmap, coupling_k)
            builder.add(src, tgt, block, t1)
            pairs[f"{t0:g}->{t1:g}"] = {"n_t0": len(src), "n_t1": len(tgt),
                                        "wall_s": round(time.perf_counter() - t_start, 2),
                                        "median_hill1": float(np.median(hill[src]))}
            print(f"[socs] {t0:g}->{t1:g}: {pairs[f'{t0:g}->{t1:g}']}")

    out = make_output(adata, "socs")
    out.obs["socs_row_mass"], out.obs["socs_hill1"], out.obs["coupling_mass_kept"] = row_mass, hill, kept
    out.uns["socs"] = {"params": dict(n_pcs=n_pcs, struct_key=struct_key, alpha=alpha, epsilon=epsilon,
                                      rho1=rho1, rho2=rho2, max_iters=max_iters, solver=solver,
                                      coupling_k=coupling_k), "pairs": pairs}
    bm.record(alpha=alpha, epsilon=epsilon, max_iters=max_iters, solver=solver)
    return out, builder.build(), builder.t_next