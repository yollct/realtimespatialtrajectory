#!/usr/bin/env python
"""Cut a benchmark input out of the MOSTA Stereo-seq mouse embryo atlas (E9.5-E16.5).

Every method wrapper reads the file this writes (contract in common.py), so all
methods see the same cells, the same normalisation and the same PCA.

The atlas is 23 GB (520k bins x 23,761 genes); only the selected rows of the raw
counts (layers['count']) are read, in sequential chunks. Steps:
  1. select timepoints / annotations, optionally subsample N cells per timepoint
  2. normalize_total(1e4) + log1p, HVGs (seurat flavour), PCA fitted on all timepoints
  3. centre the coordinates per timepoint: in the atlas, the eight sections sit
     side by side along x, each with its own offset

Runs in either the socs or the stories env.

Example (brain, 3000 cells per timepoint):
    python prepare_mosta.py --annotations Brain --max-cells-per-timepoint 3000 \
        --output ../output/mosta_brain_3k/input.h5ad
"""

import argparse
import os
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

try:  # anndata >= 0.11
    from anndata.io import read_elem
except ImportError:  # anndata 0.10
    from anndata.experimental import read_elem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABEL_KEY, PCA_KEY, SPATIAL_KEY, TIME_KEY, TIMEPOINT_KEY, describe  # noqa: E402

DEFAULT_ATLAS = "/nfs/data3/mopitas/data/stereoseq_mouseembryo/Mouse_embryo_all_stage.h5ad"


def read_csr_rows(group, rows, chunk_rows=50_000):
    """Rows of an on-disk CSR matrix, read in contiguous chunks.

    anndata's backed row indexing issues one HDF5 read per row; reading whole
    chunks and subsetting in memory is far faster on NFS.
    """
    n_cols = int(group.attrs["shape"][1])
    indptr, data, indices = group["indptr"], group["data"], group["indices"]
    pieces = []
    for lo in range(int(rows[0]), int(rows[-1]) + 1, chunk_rows):
        hi = min(lo + chunk_rows, int(rows[-1]) + 1)
        sel = rows[(rows >= lo) & (rows < hi)]
        if len(sel) == 0:
            continue
        ip = indptr[lo:hi + 1].astype(np.int64)
        a, b = ip[0], ip[-1]
        block = sp.csr_matrix((data[a:b].astype(np.float32), indices[a:b], ip - a),
                              shape=(hi - lo, n_cols))
        pieces.append(block[sel - lo])
    return sp.vstack(pieces, format="csr")


def time_of(label):
    """'E12.5' -> 12.5"""
    return float(str(label).lstrip("Ee"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=DEFAULT_ATLAS, help="MOSTA atlas .h5ad (default: %(default)s)")
    p.add_argument("--output", required=True, help="prepared .h5ad to write")
    p.add_argument("--timepoints", nargs="+", default=None,
                   help="timepoints to keep, e.g. E12.5 E13.5 E14.5 (default: all)")
    p.add_argument("--annotations", nargs="+", default=None,
                   help="annotations to keep, e.g. Brain 'Spinal cord' (default: all)")
    p.add_argument("--label-key", default="annotation",
                   help="atlas obs column copied to obs['cell_type'] (default: %(default)s)")
    p.add_argument("--max-cells-per-timepoint", type=int, default=None,
                   help="random subsample to at most this many cells per timepoint. "
                        "SOCS builds dense cells x cells matrices, so it needs this "
                        "(a few thousand) for whole-embryo or large-tissue inputs")
    p.add_argument("--n-top-genes", type=int, default=2000)
    p.add_argument("--n-pcs", type=int, default=50)
    p.add_argument("--keep-all-genes", action="store_true",
                   help="keep every gene in X (default: highly variable genes only)")
    p.add_argument("--seed", type=int, default=0, help="subsampling and PCA seed")
    args = p.parse_args()

    # ── select rows ───────────────────────────────────────────────────────────
    print(f"Reading metadata from {args.input}")
    with h5py.File(args.input, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        spatial = np.asarray(f["obsm/spatial"][:], dtype=np.float64)

        keep = np.ones(len(obs), dtype=bool)
        if args.timepoints:
            unknown = set(args.timepoints) - set(obs["timepoint"].astype(str))
            if unknown:
                raise ValueError(f"unknown timepoints {sorted(unknown)}; "
                                 f"atlas has {sorted(obs['timepoint'].astype(str).unique(), key=time_of)}")
            keep &= obs["timepoint"].astype(str).isin(args.timepoints).to_numpy()
        if args.annotations:
            unknown = set(args.annotations) - set(obs[args.label_key].astype(str))
            if unknown:
                raise ValueError(f"unknown {args.label_key} values {sorted(unknown)}; "
                                 f"atlas has {sorted(obs[args.label_key].astype(str).unique())}")
            keep &= obs[args.label_key].astype(str).isin(args.annotations).to_numpy()

        rng = np.random.default_rng(args.seed)
        rows = []
        for tp in sorted(obs.loc[keep, "timepoint"].astype(str).unique(), key=time_of):
            idx = np.flatnonzero(keep & (obs["timepoint"].astype(str) == tp).to_numpy())
            if args.max_cells_per_timepoint and len(idx) > args.max_cells_per_timepoint:
                idx = rng.choice(idx, args.max_cells_per_timepoint, replace=False)
            rows.append(idx)
        rows = np.sort(np.concatenate(rows))
        if len(rows) == 0:
            raise ValueError("selection is empty")

        print(f"Reading raw counts for {len(rows)} of {len(obs)} cells")
        counts = read_csr_rows(f["layers/count"], rows)

    adata = ad.AnnData(X=counts, obs=obs.iloc[rows].copy(), var=var.copy())
    adata.obsm["spatial_raw"] = spatial[rows]
    adata.obs[TIMEPOINT_KEY] = adata.obs["timepoint"].astype(str)
    adata.obs[TIME_KEY] = adata.obs[TIMEPOINT_KEY].map(time_of).astype(np.float64)
    order = sorted(adata.obs[TIMEPOINT_KEY].unique(), key=time_of)
    adata.obs[TIMEPOINT_KEY] = pd.Categorical(adata.obs[TIMEPOINT_KEY], categories=order)
    adata.obs[LABEL_KEY] = adata.obs[args.label_key].astype(str).astype("category")

    # ── expression ────────────────────────────────────────────────────────────
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_top_genes, flavor="seurat")
    if not args.keep_all_genes:
        adata = adata[:, adata.var["highly_variable"]].copy()
    n_pcs = min(args.n_pcs, adata.n_obs - 1, int(adata.var["highly_variable"].sum()) - 1)
    sc.pp.pca(adata, n_comps=n_pcs, mask_var="highly_variable", svd_solver="arpack",
              random_state=args.seed)
    assert PCA_KEY in adata.obsm

    # ── space: centre each section on its own centroid ────────────────────────
    xy = adata.obsm["spatial_raw"].copy()
    for t in adata.obs[TIME_KEY].unique():
        m = (adata.obs[TIME_KEY] == t).to_numpy()
        xy[m] -= xy[m].mean(axis=0)
    adata.obsm[SPATIAL_KEY] = xy

    adata.uns["prepare_params"] = {
        "source": os.path.abspath(args.input),
        "timepoints": args.timepoints or "all",
        "annotations": args.annotations or "all",
        "label_key": args.label_key,
        "max_cells_per_timepoint": args.max_cells_per_timepoint or 0,
        "n_top_genes": args.n_top_genes,
        "n_pcs": n_pcs,
        "keep_all_genes": args.keep_all_genes,
        "seed": args.seed,
    }
    for k in list(adata.uns.get("pca", {}).get("params", {})):
        if adata.uns["pca"]["params"][k] is None:  # anndata 0.10 cannot write None
            del adata.uns["pca"]["params"][k]

    describe(adata)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    adata.write_h5ad(args.output)
    print(f"Wrote {args.output}  ({adata.n_obs} cells x {adata.n_vars} genes, {n_pcs} PCs)")


if __name__ == "__main__":
    main()
