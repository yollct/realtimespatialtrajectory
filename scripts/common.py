"""Input/output contract shared by the spatiotemporal method wrappers (run_<method>.py).

Every wrapper reads one prepared .h5ad and writes the same output keys, so a
benchmark can load any method's result the same way and score them side by side.

Input, written by prepare_mosta.py:
    obs['time']         float, embryonic day (E12.5 -> 12.5)
    obs['timepoint']    the label, 'E12.5'
    obs['cell_type']    annotation used to summarise fates (MOSTA 'annotation' by default)
    obsm['spatial']     coordinates, centred per timepoint (each timepoint is its own section)
    obsm['X_pca']       PCA of log-normalised expression, fitted once over all timepoints

Output, <output>.h5ad: cells x 0 genes, same obs_names and order as the input
    obsp['coupling']    sparse N x N. Row i spreads cell i over the cells of the next
                        timepoint (its predicted descendants); each row sums to 1, rows of
                        the last timepoint are empty. Everything below is derived from it.
    obs['t_next']       time the row maps into, NaN for the last timepoint
    obsm['fate_probs']  DataFrame cells x cell types: coupling @ one-hot(cell_type)
    obs['fate']         most likely descendant cell type
    uns['method'], uns[<method>] (parameters, diagnostics), uns['benchmark'] (resources)
    plus whatever the method has natively, under keys prefixed with its name.

<output stem>_transitions.csv: mean fate_probs per (t_source, source_type), long format,
one row per (t_source, t_target, source_type, target_type).
<output stem>_resources.json: Benchmark summary (wall/CPU time, peak RSS, GPU).
"""

import os
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

TIME_KEY = "time"
TIMEPOINT_KEY = "timepoint"
LABEL_KEY = "cell_type"
SPATIAL_KEY = "spatial"
PCA_KEY = "X_pca"


# ── input ─────────────────────────────────────────────────────────────────────

def load_prepared(path):
    """Read a prepare_mosta.py output and check it has every key the wrappers use."""
    adata = ad.read_h5ad(path)
    missing = [f"obs['{k}']" for k in (TIME_KEY, TIMEPOINT_KEY, LABEL_KEY) if k not in adata.obs]
    missing += [f"obsm['{k}']" for k in (SPATIAL_KEY, PCA_KEY) if k not in adata.obsm]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}; write it with prepare_mosta.py")
    if adata.obs[TIME_KEY].dtype.kind not in "iuf":
        raise ValueError(f"obs['{TIME_KEY}'] must be numeric, got {adata.obs[TIME_KEY].dtype}")
    return adata


def consecutive_pairs(adata):
    """(t0, t1) for every pair of consecutive timepoints, in time order."""
    times = np.sort(adata.obs[TIME_KEY].unique())
    if len(times) < 2:
        raise ValueError(f"need at least two timepoints, got {list(times)}")
    return list(zip(times[:-1], times[1:]))


def cells_at(adata, t):
    """Integer positions of the cells at time t, in obs order."""
    return np.flatnonzero(adata.obs[TIME_KEY].to_numpy() == t)


def describe(adata):
    counts = adata.obs.groupby(TIMEPOINT_KEY, observed=True).size()
    order = adata.obs.groupby(TIMEPOINT_KEY, observed=True)[TIME_KEY].first().sort_values().index
    print(f"{adata.n_obs} cells, {adata.obs[LABEL_KEY].nunique()} cell types; per timepoint: "
          + ", ".join(f"{tp}={counts[tp]}" for tp in order))


# ── couplings ─────────────────────────────────────────────────────────────────

def topk_rows(tmap, k):
    """Sparsify a dense map to the k largest entries per row, rows renormalised to 1.

    Returns (block, kept): kept[i] is the share of row i's mass those k entries held,
    so the truncation can be checked. k <= 0 keeps every entry.
    """
    tmap = np.asarray(tmap, dtype=np.float64)
    n0, n1 = tmap.shape
    k = n1 if k <= 0 else min(k, n1)
    if k < n1:
        cols = np.argpartition(-tmap, k - 1, axis=1)[:, :k]
    else:
        cols = np.broadcast_to(np.arange(n1), (n0, n1))
    vals = np.take_along_axis(tmap, cols, axis=1)

    row_mass = tmap.sum(axis=1)
    kept_mass = vals.sum(axis=1)
    kept = np.divide(kept_mass, row_mass, out=np.zeros(n0), where=row_mass > 0)
    vals = np.divide(vals, kept_mass[:, None], out=np.zeros_like(vals), where=kept_mass[:, None] > 0)

    block = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n0), k), cols.ravel())),
                          shape=(n0, n1))
    block.eliminate_zeros()
    return block, kept


def knn_rows(query, reference, k):
    """Coupling that gives each query point equal weight on its k nearest reference points."""
    from sklearn.neighbors import NearestNeighbors

    k = min(k, reference.shape[0])
    nn = NearestNeighbors(n_neighbors=k).fit(reference)
    _, cols = nn.kneighbors(query)
    n0 = query.shape[0]
    return sp.csr_matrix((np.full(n0 * k, 1.0 / k), (np.repeat(np.arange(n0), k), cols.ravel())),
                         shape=(n0, reference.shape[0]))


class CouplingBuilder:
    """Collects per-pair blocks into one N x N matrix indexed like adata.obs."""

    def __init__(self, adata):
        self.n = adata.n_obs
        self.rows, self.cols, self.vals = [], [], []
        self.t_next = np.full(self.n, np.nan)

    def add(self, src, tgt, block, t1):
        """src/tgt: integer obs positions of the block's rows/columns."""
        coo = sp.coo_matrix(block)
        self.rows.append(src[coo.row])
        self.cols.append(tgt[coo.col])
        self.vals.append(coo.data)
        self.t_next[src] = t1

    def build(self):
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        return sp.csr_matrix((cat(self.vals, np.float32),
                              (cat(self.rows, np.int64), cat(self.cols, np.int64))),
                             shape=(self.n, self.n))


# ── output ────────────────────────────────────────────────────────────────────

def make_output(adata, method):
    """Empty output AnnData (cells x 0 genes) carrying the input's cell metadata."""
    out = ad.AnnData(obs=adata.obs[[TIMEPOINT_KEY, TIME_KEY, LABEL_KEY]].copy())
    out.uns["method"] = method
    return out


def fate_summary(out, coupling, t_next):
    """Descendant cell-type probabilities per cell and the per-type transition table."""
    labels = out.obs[LABEL_KEY].astype("category")
    types = labels.cat.categories
    n = out.n_obs
    onehot = sp.csr_matrix((np.ones(n), (np.arange(n), labels.cat.codes.to_numpy())),
                           shape=(n, len(types)))
    probs = np.asarray((coupling @ onehot).todense(), dtype=np.float64)
    has_next = ~np.isnan(t_next)
    probs[~has_next] = np.nan

    fate = np.full(n, None, dtype=object)
    fate[has_next] = np.asarray(types)[np.argmax(probs[has_next], axis=1)]
    fate = pd.Categorical(fate, categories=types)
    probs_df = pd.DataFrame(probs, index=out.obs_names, columns=[str(t) for t in types])

    src = pd.DataFrame(probs[has_next], columns=list(types))
    src["t_source"] = out.obs[TIME_KEY].to_numpy()[has_next]
    src["t_target"] = t_next[has_next]
    src["source_type"] = labels.to_numpy()[has_next]
    keys = ["t_source", "t_target", "source_type"]
    grouped = src.groupby(keys, observed=True)
    table = grouped[list(types)].mean()
    table = table.reset_index().melt(id_vars=keys, var_name="target_type", value_name="prob")
    table = table.merge(grouped.size().rename("n_source_cells").reset_index(), on=keys)

    tp_of = out.obs.groupby(TIME_KEY, observed=True)[TIMEPOINT_KEY].first().astype(str).to_dict()
    table.insert(0, "source_timepoint", table["t_source"].map(tp_of))
    table.insert(1, "target_timepoint", table["t_target"].map(tp_of))
    table = table.sort_values(keys + ["target_type"]).reset_index(drop=True)
    return probs_df, fate, table


def sibling_path(output, suffix):
    stem = output[:-5] if output.endswith(".h5ad") else output
    return stem + suffix


def finish_output(out, coupling, t_next, bm, output, resources=None, transitions=None):
    """Derive the shared fate outputs from the coupling and write all three files."""
    resources = resources or sibling_path(output, "_resources.json")
    transitions = transitions or sibling_path(output, "_transitions.csv")

    out.obsp["coupling"] = coupling
    out.obs["t_next"] = t_next
    probs_df, fate, table = fate_summary(out, coupling, t_next)
    out.obsm["fate_probs"] = probs_df
    out.obs["fate"] = fate
    table.insert(0, "method", out.uns["method"])

    out.uns = _writable(dict(out.uns))
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    bm.attach(out)
    with bm.phase("write"):
        out.write_h5ad(output)
        table.to_csv(transitions, index=False)
    print(f"Wrote {output}\n      {transitions}")
    bm.write_json(resources)


def _writable(obj):
    """anndata 0.10 cannot write None or tuples into uns."""
    if isinstance(obj, Mapping):
        return {str(k): _writable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_writable(v) for v in obj]
    if obj is None:
        return "None"
    return obj
