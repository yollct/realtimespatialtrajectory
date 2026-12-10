"""Negative control for celltransition: each cell maps evenly onto k random cells of the next
timepoint. k=2 by default, close to the 1-2 effective descendants of the methods."""

import numpy as np
import scipy.sparse as sp

from common import CouplingBuilder, cells_at, consecutive_pairs, make_output

SUPPORTED = ("celltransition",)


def celltransition(adata, bm, coupling_k=2, seed=0):
  rng = np.random.default_rng(seed)
  builder = CouplingBuilder(adata)
  for t0, t1 in consecutive_pairs(adata):
    src, tgt = cells_at(adata, t0), cells_at(adata, t1)
    k = min(coupling_k, len(tgt))
    cols = np.stack([rng.choice(len(tgt), size=k, replace=False) for _ in src])
    block = sp.csr_matrix((np.full(cols.size, 1.0 / k), (np.repeat(np.arange(len(src)), k), cols.ravel())), shape=(len(src), len(tgt)))
    builder.add(src, tgt, block, t1)
  return make_output(adata, "random_transition"), builder.build(), builder.t_next
