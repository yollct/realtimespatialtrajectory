"""Figures of the evaluation: static PNGs (matplotlib).

Colors follow the reference palette of the dataviz skill: one categorical hue per method in a
fixed order (slots 1-4: blue, orange, aqua, yellow), the native mapping solid and the shared
adapter dashed in the method's hue, the random control in neutral gray; one blue sequential
ramp for heatmaps. Values are in metrics_summary.csv and the transition matrix CSVs (the table
view), which the yellow and orange slots need on a white background.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
METHOD_COLORS = {"socs": "#257de0", "moscot": "#f47230", "stvcr": "#00b894", "stories": "#f2a600"}
CONTROL_COLOR = "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list(
  "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
# for matrices of shares: zero recedes into the white surface
ZERO_WHITE = LinearSegmentedColormap.from_list(
  "blue_from_white", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
NO_VALUE = "#efefef"

HEATMAP_PROXIES = [
  ("PX02", "Geometry\ncorr. (rho)"), ("PX03", "kNN\npreservation"), ("PX04", "Similarity\nR²"),
  ("PX05", "Expression\nchange (50 PCs)"), ("PX07", "Expression\nchange (20 PCs)"), ("PX08", "Same-label\nmass"),
  ("PX09", "Descendant\ndomains"), ("PX11", "Ancestor\ndomains"),
]
HORIZON_PANELS = [
  ("PX02", "Geometry correlation (Spearman)"),
  ("PX03", "kNN preservation (k=15); chance k/(n-1)\nrises when few sources have mass"),
  ("PX04", "Similarity-transform R²"), ("PX05", "Expression change (50 PCs, PC units²)"),
  ("PX08", "Same-label mass"), ("PX09", "Descendant domains per label (mean)"),
  ("retained_mass", "Retained mass (mean row sum)"),
]

plt.rcParams.update({
  "font.size": 9, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT, "xtick.color": TEXT_SECONDARY,
  "ytick.color": TEXT_SECONDARY, "text.color": TEXT, "axes.titlesize": 10, "figure.dpi": 150,
})


def mapping_label(method, config):
  return f"{method} · {config}"


def line_style(method, adapter):
  if method == "random_transition":
    return dict(color=CONTROL_COLOR, linestyle=":", linewidth=2, marker="o", markersize=4)
  return dict(color=METHOD_COLORS.get(method, TEXT), linestyle="-" if adapter == "none" else "--", linewidth=2,
              marker="o" if adapter == "none" else "s", markersize=4)


def tidy(ax):
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  ax.grid(axis="y", color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)


def mapping_order(df):
  """Methods in palette order, native before adapter, the control last."""
  order = {m: i for i, m in enumerate(list(METHOD_COLORS) + ["random_transition"])}
  keys = df[["method", "config", "adapter"]].drop_duplicates()
  keys = keys.assign(o=keys["method"].map(order).fillna(99), a=(keys["adapter"] != "none").astype(int))
  return [tuple(r) for r in keys.sort_values(["o", "a"])[["method", "config", "adapter"]].to_numpy()]


def proxy_heatmap(long_df, subset, path):
  """Mappings x proxies on adjacent intervals (mean over the 7 intervals).

  Colour is scaled per column from its min to its max: these are descriptive proxies, so the
  colour shows position within a column, not better or worse."""
  ok = long_df[(long_df["metric_class"] == "proxy") & (long_df["status"] == "ok") & (long_df["row_subset"] == subset)
               & (long_df["horizon_steps"] == 1)]
  keys = mapping_order(ok)
  ids = [i for i, _ in HEATMAP_PROXIES]
  values = np.full((len(keys), len(ids)), np.nan)
  for r, (method, config, adapter) in enumerate(keys):
    sel = ok[(ok["method"] == method) & (ok["config"] == config) & (ok["adapter"] == adapter)]
    means = sel.groupby("metric_id")["value"].mean()
    values[r] = [means.get(i, np.nan) for i in ids]
  lo, hi = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
  scaled = (values - lo) / np.where(hi > lo, hi - lo, 1)

  fig, ax = plt.subplots(figsize=(1.25 * len(ids) + 2.5, 0.5 * len(keys) + 1.6))
  colors = SEQUENTIAL(np.nan_to_num(scaled))
  colors[np.isnan(values)] = matplotlib.colors.to_rgba(NO_VALUE)
  ax.imshow(colors, aspect="auto")
  for r in range(len(keys)):
    for c in range(len(ids)):
      v = values[r, c]
      text = "n/a" if np.isnan(v) else f"{v:.3g}"
      dark = not np.isnan(v) and scaled[r, c] > 0.55
      ax.text(c, r, text, ha="center", va="center", fontsize=8, color="white" if dark else TEXT)
  ax.set_xticks(range(len(ids)), [label for _, label in HEATMAP_PROXIES], fontsize=8)
  ax.set_yticks(range(len(keys)), [mapping_label(m, c) for m, c, _ in keys])
  ax.tick_params(length=0)
  for side in ax.spines.values():
    side.set_visible(False)
  ax.set_title(f"Proxies on adjacent intervals ({subset}, mean of 7). Colour: position within each column, not better/worse",
               loc="left", fontsize=9)
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)


def proxies_vs_horizon(long_df, subset, path):
  """Each proxy against the horizon in days (mean over start intervals), one line per mapping."""
  rows = long_df[(long_df["metric_class"] == "proxy") & (long_df["row_subset"] == subset)]
  keys = mapping_order(rows)
  fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
  for ax, (metric, title) in zip(axes.ravel(), HORIZON_PANELS):
    for method, config, adapter in keys:
      sel = rows[(rows["method"] == method) & (rows["config"] == config) & (rows["adapter"] == adapter)]
      if metric == "retained_mass":
        # one value per block: take it from any one proxy's rows
        sel = sel[sel["metric_id"] == "PX01"]
        curve = sel.groupby("horizon_steps")["retained_mass"].mean()
      else:
        sel = sel[(sel["metric_id"] == metric) & (sel["status"] == "ok")]
        curve = sel.groupby("horizon_steps")["value"].mean()
      if len(curve):
        ax.plot(curve.index, curve.to_numpy(), label=mapping_label(method, config), **line_style(method, adapter))
    ax.set_title(title, loc="left")
    ax.set_xlabel("Horizon (days)")
    ax.set_xticks(range(1, 8))
    tidy(ax)
  legend_ax = axes.ravel()[-1]
  legend_ax.axis("off")
  handles, labels = axes.ravel()[0].get_legend_handles_labels()
  legend_ax.legend(handles, labels, loc="center left", frameon=False, title="Mapping")
  fig.suptitle(f"Proxies vs horizon ({subset}); missing points: fewer than 2 sources with mass", x=0.01, ha="left")
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)


def domain_heatmaps(matrix_df, name, path):
  """Source-equal tissue transition matrices M[a, b] of one mapping, one panel per adjacent interval."""
  adjacent = matrix_df[(matrix_df["name"] == name) & (matrix_df["horizon_steps"] == 1)]
  intervals = sorted(adjacent.groupby(["source_time", "target_time"]).groups)
  if not intervals:
    return
  fig, axes = plt.subplots(2, 4, figsize=(30, 17), gridspec_kw=dict(wspace=0.75, hspace=0.55))
  image = None
  for ax, (t0, t1) in zip(axes.ravel(), intervals):
    group = adjacent[(adjacent["source_time"] == t0) & (adjacent["target_time"] == t1)]
    wide = group.pivot(index="source_label", columns="target_label", values="source_equal").fillna(0.0)
    image = ax.imshow(wide.to_numpy(), cmap=ZERO_WHITE, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(wide.shape[1]), wide.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(wide.shape[0]), wide.index, fontsize=6)
    ax.set_title(f"E{t0:g} → E{t1:g}", loc="left")
    ax.tick_params(length=0)
  for ax in axes.ravel()[len(intervals):]:
    ax.axis("off")
  if image is not None:
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6, label="Share of a source label's cells' mass (source-equal)")
  fig.suptitle(f"{name}: tissue transition matrices (rows: source tissue, columns: target tissue); "
               "descriptive, different tissues are not errors", x=0.01, ha="left")
  fig.savefig(path, bbox_inches="tight")
  plt.close(fig)


def make_all(outdir, long_df, matrix_df, names):
  figures = outdir / "figures"
  for subset in ("own_eligible", "shared_eligible"):
    proxy_heatmap(long_df, subset, figures / f"proxy_heatmap_{subset}.png")
    proxies_vs_horizon(long_df, subset, figures / f"proxies_vs_horizon_{subset}.png")
  for name in names:
    domain_heatmaps(matrix_df, name, figures / f"domain_transition_{name.replace('/', '__')}.png")
