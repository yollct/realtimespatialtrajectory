"""moscot task functions (Klein et al. 2025). Supported task: celltransition. A baseline.

spatial=True (default)  SpatioTemporalProblem: fused Gromov-Wasserstein between consecutive
                        timepoints. The linear term compares expression (the first n_pcs
                        columns of X_pca); the
                        quadratic term compares the spatial distances within each section,
                        so the map does not depend on how each section is placed or rotated.
                        alpha weighs the quadratic (spatial) term against the linear one.
spatial=False           TemporalProblem: plain entropic OT on expression only, i.e. moscot as
                        for single-cell data (Waddington-OT).

The transport plan of a pair is never materialized: its rows are read in batches with
solution.push, which also works for low-rank solutions (rank > 0), moscot's way to scale to
large timepoints. Each row is then cut to its coupling_k largest entries and renormalized.

Like SOCS, moscot maps between two observed timepoints and has no dynamics to run forward, so
there is no extrapolation() here. Growth is not modelled beyond the unbalancedness tau_a/tau_b:
moscot's proliferation/apoptosis marginals need gene sets, which this input does not carry.
"""

import numpy as np
import pandas as pd

from common import (PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder, cells_at,
                    consecutive_pairs, make_output, topk_rows)

SUPPORTED = ("celltransition",)


def celltransition(adata, bm, n_pcs=50, spatial=True, alpha=0.5, epsilon=1e-3, tau_a=1.0,
                   tau_b=1.0, rank=-1, coupling_k=50, row_batch=2000, max_iterations=None,
                   device=None):
    """Returns (out, coupling, t_next) for common.finish_output."""
    import anndata as ad
    import jax
    from moscot.problems.spatiotemporal import SpatioTemporalProblem
    from moscot.problems.time import TemporalProblem

    n_pcs = min(n_pcs, adata.obsm[PCA_KEY].shape[1])
    times = adata.obs[TIME_KEY].to_numpy(dtype=float)
    # a lean copy: moscot only needs time, expression and positions
    # (moscot refuses an AnnData without variables, so X holds the expression too)
    x_expr = np.asarray(adata.obsm[PCA_KEY][:, :n_pcs], dtype=np.float32)
    work = ad.AnnData(
        X=x_expr,
        obs=pd.DataFrame({TIME_KEY: pd.Categorical(times)}, index=adata.obs_names.astype(str)),
        var=pd.DataFrame(index=[f"dim_{i}" for i in range(n_pcs)]),
        obsm={"X_expr": x_expr, SPATIAL_KEY: np.asarray(adata.obsm[SPATIAL_KEY], dtype=np.float32)},
    )
    joint_attr = {"attr": "obsm", "key": "X_expr"}
    solve_kw = dict(epsilon=epsilon, tau_a=tau_a, tau_b=tau_b, rank=rank, device=device)
    if max_iterations is not None:
        solve_kw["max_iterations"] = max_iterations

    with bm.phase("fit"):
        if spatial:
            problem = SpatioTemporalProblem(work).prepare(time_key=TIME_KEY, spatial_key=SPATIAL_KEY,
                                                          joint_attr=joint_attr)
            problem = problem.solve(alpha=alpha, **solve_kw)
        else:
            problem = TemporalProblem(work).prepare(time_key=TIME_KEY, joint_attr=joint_attr)
            problem = problem.solve(**solve_kw)

    builder = CouplingBuilder(adata)
    kept, row_mass = np.full(adata.n_obs, np.nan), np.full(adata.n_obs, np.nan)
    pairs = {}
    with bm.phase("predict"):
        solutions = {(float(k[0]), float(k[1])): p.solution for k, p in problem.problems.items()}
        for t0, t1 in consecutive_pairs(adata):
            src, tgt = cells_at(adata, t0), cells_at(adata, t1)
            solution = solutions[(t0, t1)]
            if solution.shape != (len(src), len(tgt)):
                raise RuntimeError(f"{t0}->{t1}: moscot plan has shape {solution.shape}, "
                                   f"expected {(len(src), len(tgt))}")
            for start in range(0, len(src), row_batch):
                rows = np.arange(start, min(start + row_batch, len(src)))
                onehot = np.zeros((len(src), len(rows)), dtype=np.float32)
                onehot[rows, np.arange(len(rows))] = 1.0
                block = np.asarray(solution.push(onehot), dtype=np.float64).T  # rows x targets
                row_mass[src[rows]] = block.sum(axis=1) * len(src)
                sparse_block, kept[src[rows]] = topk_rows(block, coupling_k)
                sub_src = src[rows]
                builder.add(sub_src, tgt, sparse_block, t1)
            pairs[f"{t0:g}->{t1:g}"] = {"n_t0": len(src), "n_t1": len(tgt),
                                        "converged": bool(solution.converged),
                                        "cost": float(solution.cost)}
            print(f"[moscot] {t0:g}->{t1:g}: {pairs[f'{t0:g}->{t1:g}']}", flush=True)

    out = make_output(adata, "moscot")
    out.obs["moscot_row_mass"], out.obs["coupling_mass_kept"] = row_mass, kept
    out.uns["moscot"] = {"params": dict(n_pcs=n_pcs, spatial=spatial, alpha=alpha, epsilon=epsilon,
                                        tau_a=tau_a, tau_b=tau_b, rank=rank, coupling_k=coupling_k),
                         "pairs": pairs, "jax_backend": jax.default_backend()}
    bm.record(spatial=spatial, alpha=alpha, epsilon=epsilon, rank=rank)
    return out, builder.build(), builder.t_next
