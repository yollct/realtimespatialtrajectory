#!/usr/bin/env python
"""Run SOCS (Bryan, Farhi & Cleary 2025) on every pair of consecutive timepoints.

SOCS solves a fused unbalanced Gromov-Wasserstein problem per pair (t0 -> t1):
expression distances between the timepoints, spatial distances within each one,
and an extra distance between cells of different "contiguous structures" so that
a structure's cells keep their descendants together.

Input: a prepare_mosta.py file. Output: the shared contract in common.py, plus
    obs['socs_row_mass']  row sum of the raw map x n_t0 (1 = mass conserved;
                          the map is unbalanced, so this is a growth-like signal)
    obs['socs_hill1']     order-1 Hill number of the cell's row: the effective number
                          of descendants. The SOCS README tunes epsilon so that the
                          median is between 1 and 2.
    obs['coupling_mass_kept']  share of the row mass kept by --coupling-k
    uns['socs']           parameters and per-pair diagnostics
    --save-tmaps DIR      the raw dense maps, one .npz per pair (float32)

Cost: SOCS builds dense float64 matrices of n_t0 x n_t0, n_t1 x n_t1 and n_t0 x n_t1
and runs all --max-iters iterations; the repo sets the stopping tolerance to 1e-30.
Memory grows with n^2, time with n^3 per iteration, so subsample in prepare_mosta.py.

Structures: SOCS expects a few hand-segmented contiguous units (airways, glomeruli in
the paper), with every other cell exempted through --struct-excl. MOSTA has no such
segmentation, so the default is --struct-key none: one structure, no structural term,
which leaves SOCS's fused unbalanced GW solver. --struct-key cell_type uses the 24 tissue
labels instead. On a 1,500-cells-per-stage test (E9.5-E11.5) that gave mirrored maps and
fewer cells mapped to their own type, and it hands SOCS the labels a benchmark scores.

Like any GW method, SOCS cannot tell a section from its mirror image or rotation
from within-section distances alone. Only the expression term breaks that tie. Check
the orientation of the maps, e.g. corr(xy, coupling @ xy_next).

Example:
    python run_socs.py --input ../output/mosta_brain_3k/input.h5ad \
        --output ../output/mosta_brain_3k/socs.h5ad
"""

import argparse
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_utils import Benchmark  # noqa: E402
from common import (LABEL_KEY, PCA_KEY, SPATIAL_KEY, TIME_KEY, CouplingBuilder,  # noqa: E402
                    cells_at, consecutive_pairs, describe, finish_output, load_prepared,
                    make_output, topk_rows)

DEFAULT_REPO = "/nfs/data3/mopitas/tools/SOCS"
STRUCT_COL = "_socs_struct"
EXPR_KEY = "_socs_expr"


def import_socs_model(repo):
    """SOCSModel from a clone of github.com/algo-bio-lab/SOCS.

    socs/__init__.py also imports socs.analysis (diffxpy, shapely, statsmodels),
    which the solver never uses. Registering the package without running its
    __init__ means only socs.ot's own imports (torch, POT, fugw) are needed.
    """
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
    """exp(Shannon entropy) of each row after normalising it to sum 1."""
    p = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return np.exp(h)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="prepared .h5ad (prepare_mosta.py)")
    p.add_argument("--output", required=True, help="output .h5ad")
    p.add_argument("--resources", default=None, help="resources JSON (default: <output stem>_resources.json)")
    p.add_argument("--transitions", default=None, help="transition table (default: <output stem>_transitions.csv)")
    p.add_argument("--socs-repo", default=DEFAULT_REPO, help="clone of algo-bio-lab/SOCS (default: %(default)s)")

    g = p.add_argument_group("SOCS (--alpha to --solver default to SOCSModel.infer_map's values)")
    g.add_argument("--n-pcs", type=int, default=50, help="PCs of obsm['X_pca'] used as expression (default: %(default)s)")
    g.add_argument("--struct-key", default="none",
                   help=f"obs column of structure labels, e.g. {LABEL_KEY}; 'none' = no structural term "
                        "(default: %(default)s, see the note above)")
    g.add_argument("--struct-excl", nargs="*", default=[],
                   help="structure labels exempt from the constraint (not expected to develop as a unit)")
    g.add_argument("--alpha", type=float, default=0.5,
                   help="expression vs geometry trade-off; README: 0.1-0.5 on CPU, 1e-5-1e-3 with fugw_gpu")
    g.add_argument("--epsilon", type=float, default=0.01,
                   help="entropic regularisation; README: pick so median Hill number is 1-2 (typically 0.001-0.01)")
    g.add_argument("--rho1", type=float, default=100.0, help="row unbalancedness (README: ~100)")
    g.add_argument("--rho2", type=float, default=100.0, help="column unbalancedness (README: ~100)")
    g.add_argument("--max-iters", type=int, default=1000, help="outer iterations, all of which are run")
    g.add_argument("--solver", choices=["fugw_cpu", "fugw_gpu"], default="fugw_cpu",
                   help="fugw_gpu is a different solver (fugw.FUGW) and ignores --rho2")

    g = p.add_argument_group("run")
    g.add_argument("--coupling-k", type=int, default=50,
                   help="entries kept per row in obsp['coupling'] (0 = all) (default: %(default)s)")
    g.add_argument("--save-tmaps", default=None, metavar="DIR", help="also write each raw dense map to DIR")
    g.add_argument("--max-cells", type=int, default=20000,
                   help="refuse timepoints larger than this; dense matrices would not fit (default: %(default)s)")
    g.add_argument("--threads", type=int, default=None, help="torch threads (default: CPUs this job may use)")
    args = p.parse_args()

    import torch
    torch.set_num_threads(args.threads or len(os.sched_getaffinity(0)))
    SOCSModel = import_socs_model(args.socs_repo)

    with Benchmark("socs") as bm:
        with bm.phase("load"):
            adata = load_prepared(args.input)
        describe(adata)
        bm.set_dataset_size(adata)

        sizes = adata.obs.groupby(TIME_KEY).size()
        too_big = sizes[sizes > args.max_cells]
        if len(too_big):
            raise SystemExit(f"timepoints {dict(too_big)} have more than --max-cells={args.max_cells} cells. "
                             "SOCS holds several dense n x n float64 matrices per pair; subsample with "
                             "prepare_mosta.py --max-cells-per-timepoint, or raise --max-cells if memory allows.")

        n_pcs = min(args.n_pcs, adata.obsm[PCA_KEY].shape[1])
        adata.obsm[EXPR_KEY] = np.ascontiguousarray(adata.obsm[PCA_KEY][:, :n_pcs], dtype=np.float64)
        if args.struct_key.lower() == "none":
            adata.obs[STRUCT_COL] = "all"  # one structure: the structural term is zero
        else:
            adata.obs[STRUCT_COL] = adata.obs[args.struct_key].astype(str)

        model = SOCSModel(adata, time_key=TIME_KEY, spatial_key=SPATIAL_KEY,
                          expr_key=EXPR_KEY, struct_key=STRUCT_COL)
        builder = CouplingBuilder(adata)
        row_mass = np.full(adata.n_obs, np.nan)
        hill = np.full(adata.n_obs, np.nan)
        kept = np.full(adata.n_obs, np.nan)
        pairs = {}
        if args.save_tmaps:
            os.makedirs(args.save_tmaps, exist_ok=True)

        with bm.phase("fit"):
            for t0, t1 in consecutive_pairs(adata):
                src, tgt = cells_at(adata, t0), cells_at(adata, t1)
                name = f"E{t0:g}->E{t1:g}"
                print(f"\n[socs] {name}: {len(src)} x {len(tgt)} cells, {args.max_iters} iterations")
                t_start = time.perf_counter()
                tmap = model.infer_map(t0, t1, alpha=args.alpha, epsilon=args.epsilon,
                                       rho1=args.rho1, rho2=args.rho2, max_iters=args.max_iters,
                                       struct_excl=list(args.struct_excl), method=args.solver,
                                       verbose=True)
                tmap = np.asarray(tmap, dtype=np.float64)
                wall = time.perf_counter() - t_start
                if tmap.shape != (len(src), len(tgt)) or not np.isfinite(tmap).all():
                    raise RuntimeError(f"{name}: SOCS returned a {tmap.shape} map with non-finite "
                                       "entries; try a larger --epsilon")

                row_mass[src] = tmap.sum(axis=1) * len(src)
                hill[src] = hill1(tmap)
                block, kept[src] = topk_rows(tmap, args.coupling_k)
                builder.add(src, tgt, block, t1)
                pairs[name] = {
                    "t0": float(t0), "t1": float(t1), "n_t0": len(src), "n_t1": len(tgt),
                    "total_mass": float(tmap.sum()),
                    "median_hill1": float(np.median(hill[src])),
                    "median_mass_kept": float(np.median(kept[src])),
                    "wall_s": round(wall, 2),
                }
                print(f"[socs] {name}: {wall:.1f}s, total mass {tmap.sum():.3f}, "
                      f"median Hill number {np.median(hill[src]):.2f}, "
                      f"median mass kept by top-{args.coupling_k} {np.median(kept[src]):.3f}")
                if args.save_tmaps:
                    path = os.path.join(args.save_tmaps, f"socs_tmap_E{t0:g}_E{t1:g}.npz")
                    np.savez_compressed(path, tmap=tmap.astype(np.float32),
                                        source=adata.obs_names[src].to_numpy(dtype=str),
                                        target=adata.obs_names[tgt].to_numpy(dtype=str))
                del tmap

        out = make_output(adata, "socs")
        out.obs["socs_row_mass"] = row_mass
        out.obs["socs_hill1"] = hill
        out.obs["coupling_mass_kept"] = kept
        out.uns["socs"] = {
            "params": {k: v for k, v in vars(args).items()
                       if k not in ("input", "output", "resources", "transitions")} | {"n_pcs_used": n_pcs},
            "pairs": pairs,
        }
        bm.record(alpha=args.alpha, epsilon=args.epsilon, rho1=args.rho1, rho2=args.rho2,
                  max_iters=args.max_iters, struct_key=args.struct_key, solver=args.solver)
        finish_output(out, builder.build(), builder.t_next, bm, args.output,
                      args.resources, args.transitions)


if __name__ == "__main__":
    main()
