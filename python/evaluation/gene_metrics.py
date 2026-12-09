"""Gene-level consistency of a mapping (PX16) and marker gene dynamics (PX17, PX18).

All three read the observed log-normalised expression of the 2,000 HVGs (layers['normalized'][:, var.hvg]), the
same genes for every method. Like the other proxies they describe a mapping; they are not accuracy (MOSTA has no
ground truth of which bin descends from which).

Notation, for a block from day t to day u: P row-normalised, rows with mass only; x = expression of the source bins,
y = expression of the target bins, B = P @ y / row mass = the expression a source's descendants have on average.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_DETECTED = 0.05  # PX16: a gene counts if detected in at least 5% of the bins of both days
MIN_SOURCES = 20
N_MARKERS = 10  # markers per (day, tissue)
MARKER_MIN_BINS = 10  # a tissue needs at least 10 bins on that day
MARKER_MIN_DETECTED = 0.25  # a marker is detected in at least 25% of the tissue's bins
MIN_PAIRS = 20  # PX17 and PX18 need at least 20 (tissue, marker) pairs


def hvg_expression(data):
  """Dense log-normalised expression of the HVGs (cells x genes) and the gene names."""
  hvg = data.var["hvg"].to_numpy(dtype=bool)
  X = data.layers["normalized"][:, hvg]
  X = X.toarray() if sp.issparse(X) else np.asarray(X)
  return np.asarray(X, dtype=np.float64), data.var_names[hvg].astype(str).to_numpy()


def barycentres(P, Y):
  mass = P.sum(axis=1)
  return (P @ Y) / mass[:, None]


def genes_for(x, y, min_detected=MIN_DETECTED):
  """Genes detected in at least min_detected of the bins of both days, with nonzero variance on both."""
  return (((x > 0).mean(axis=0) >= min_detected) & ((y > 0).mean(axis=0) >= min_detected)
          & (x.var(axis=0) > 0) & (y.var(axis=0) > 0))


def column_pearson(A, B):
  """Pearson correlation of every column of A with the same column of B; NaN where one is constant (up to
  rounding: a spread below 1e-12 of the column's magnitude counts as constant)."""
  a = A - A.mean(axis=0)
  b = B - B.mean(axis=0)
  constant = ((np.ptp(A, axis=0) <= 1e-12 * (np.abs(A).max(axis=0) + 1e-300))
              | (np.ptp(B, axis=0) <= 1e-12 * (np.abs(B).max(axis=0) + 1e-300)))
  denominator = np.sqrt((a**2).sum(axis=0) * (b**2).sum(axis=0))
  with np.errstate(invalid="ignore", divide="ignore"):
    return np.where(~constant & (denominator > 0), (a * b).sum(axis=0) / denominator, np.nan)


def gene_consistency(P, x, y, genes):
  """PX16: per gene, the Pearson correlation over source bins between a bin's own expression and the mean
  expression of its descendants; the median over genes.

  1 for an identity map, about 0 for a random one. Pearson ignores means, so a balanced plan gets no credit for
  matching population means. Smoother maps lose variance in B but not correlation; read it with DX01."""
  if len(P) < MIN_SOURCES or genes.sum() == 0:
    return None, np.full(len(genes), np.nan)
  r = np.full(len(genes), np.nan)
  r[genes] = column_pearson(x[:, genes], barycentres(P, y[:, genes]))
  finite = np.isfinite(r)
  return (float(np.median(r[finite])) if finite.any() else None), r


def select_markers(X, labels, times, genes, n_markers=N_MARKERS, min_bins=MARKER_MIN_BINS,
                   min_detected=MARKER_MIN_DETECTED):
  """Marker genes of every tissue on every day, from the observed data only, before any mapping is seen.

  For a tissue a with at least min_bins bins on day t: the HVGs detected in at least min_detected of its bins,
  ranked by mean(a) - mean(rest of day t); the top n_markers (ties to the lower gene index)."""
  labels = np.asarray(labels, dtype=str)
  rows = []
  for t in np.unique(times):
    day = np.isclose(times, t)
    for a in np.unique(labels[day]):
      inside = day & (labels == a)
      rest = day & (labels != a)
      if inside.sum() < min_bins or rest.sum() == 0:
        continue
      delta = X[inside].mean(axis=0) - X[rest].mean(axis=0)
      candidates = np.flatnonzero((X[inside] > 0).mean(axis=0) >= min_detected)
      order = candidates[np.argsort(-delta[candidates], kind="stable")][:n_markers]
      for rank, g in enumerate(order):
        rows.append(dict(time=float(t), label=a, gene_index=int(g), gene=str(genes[g]), delta=float(delta[g]),
                         n_bins=int(inside.sum()), rank=rank + 1))
  return pd.DataFrame(rows)


def marker_dynamics(P, x, y, src_labels, tgt_labels, markers, min_pairs=MIN_PAIRS, min_bins=MARKER_MIN_BINS):
  """PX17 and PX18 for one block, from the markers of the source day.

  s_ag = mean over sources of tissue a of x_g - mean over all sources of x_g   (source specificity)
  d_ag = the same for B, the descendants' expression                           (descendant specificity)
  o_ag = the same on the target day, over targets labelled a                   (observed specificity at day u)

  PX17 (marker retention) = sum s*d / sum s^2: 1 for an identity map, 0 for a map whose rows are all equal (random
  maps are near 0). It needs no target labels. Marker selection favours large s, which pulls every map below 1.
  PX18 (marker agreement) = Pearson(d, o) over tissues present on both days: a map that keeps each bin in its own
  tissue scores about 1, so it is the gene-level counterpart of the same-tissue mass PX08."""
  src_labels, tgt_labels = np.asarray(src_labels, dtype=str), np.asarray(tgt_labels, dtype=str)
  out = {"px17": None, "px18": None, "n_pairs_px17": 0, "n_pairs_px18": 0}
  if len(P) < MIN_SOURCES or markers.empty:
    return out
  genes = np.unique(markers["gene_index"].to_numpy())
  B = barycentres(P, y[:, genes])
  xs = x[:, genes]
  column = {g: k for k, g in enumerate(genes)}
  s_values, d_values, o_values, d_for_o = [], [], [], []
  x_mean, b_mean, y_mean = xs.mean(axis=0), B.mean(axis=0), y[:, genes].mean(axis=0)
  for (a, g) in markers[["label", "gene_index"]].itertuples(index=False):
    inside = src_labels == a
    if inside.sum() < min_bins:
      continue
    k = column[g]
    s, d = xs[inside, k].mean() - x_mean[k], B[inside, k].mean() - b_mean[k]
    s_values.append(s)
    d_values.append(d)
    target_inside = tgt_labels == a
    if target_inside.sum() >= min_bins:
      o_values.append(y[target_inside, g].mean() - y_mean[k])
      d_for_o.append(d)
  s_values, d_values = np.array(s_values), np.array(d_values)
  out["n_pairs_px17"], out["n_pairs_px18"] = len(s_values), len(o_values)
  if len(s_values) >= min_pairs and (s_values**2).sum() > 0:
    out["px17"] = float((s_values * d_values).sum() / (s_values**2).sum())
  if len(o_values) >= min_pairs and np.ptp(o_values) > 0 and np.ptp(d_for_o) > 0:
    out["px18"] = float(np.corrcoef(d_for_o, o_values)[0, 1])
  return out
