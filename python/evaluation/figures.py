"""Figures of the evaluation: static PNGs (matplotlib).

Colors follow the reference palette of the dataviz skill: one categorical hue per method in a
fixed order (slots 1-4: blue, orange, aqua, yellow), the main mapping solid and each supplementary
ablation in the method's hue with its own dash, the random control in neutral gray; one blue
sequential ramp for heatmaps. Values are in metrics_summary.csv and the transition matrix CSVs
(the table view), which the yellow and orange slots need on a white background. Every title says
these are consistency proxies, not trajectory accuracy.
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
  ("PX02", "Spatial\nlayout (rho)"), ("PX03", "Spatial\nkNN"), ("PX04", "Spatial\nsimilarity R²"),
  ("PX05", "Expression\nchange (50 PCs)"), ("PX13", "Expression\nkNN"), ("PX15", "Expression\ndistances (rho)"),
  ("PX16", "Gene\nconsistency"), ("PX17", "Marker\nretention"), ("PX18", "Marker\nagreement"),
  ("PX08", "Same-tissue\nmass"), ("PX09", "Tissue\nspread"), ("DX01", "Targets\nper source"),
]
HORIZON_PANELS = [
  ("PX02", "Spatial layout correlation (Spearman)"),
  ("PX03", "Spatial kNN preservation (k=15)"),
  ("PX04", "Spatial similarity R²"), ("PX05", "Expression change (50 PCs, PC units²)"),
  ("PX13", "Expression kNN preservation (k=15)"), ("PX15", "Expression distance correlation (Spearman)"),
  ("PX16", "Gene-level consistency (median r)"), ("PX17", "Marker retention"),
  ("PX08", "Same-tissue mass"), ("PX09", "Tissue spread (descendant tissues per tissue)"),
  ("retained_mass", "Retained mass (mean row sum)"),
]
CONFIG_DASH = {"cellrank": (0, (1, 1.5)), "fgw_ode10": (0, (5, 2)), "adapter": (0, (2, 2))}

plt.rcParams.update({
  "font.size": 9, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT, "xtick.color": TEXT_SECONDARY,
  "ytick.color": TEXT_SECONDARY, "text.color": TEXT, "axes.titlesize": 10, "figure.dpi": 150,
})


def mapping_label(method, config):
  return f"{method} · {config}"


def line_style(method, config):
  if method == "random_transition":
    return dict(color=CONTROL_COLOR, linestyle=":", linewidth=2, marker="o", markersize=4)
  dash = CONFIG_DASH.get(config, "-")
  return dict(color=METHOD_COLORS.get(method, TEXT), linestyle=dash, linewidth=2,
              marker="o" if dash == "-" else "s", markersize=4)


def tidy(ax):
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  ax.grid(axis="y", color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)


def mapping_order(df):
  """Methods in palette order, the main mapping before its ablations, the control last."""
  order = {m: i for i, m in enumerate(list(METHOD_COLORS) + ["random_transition"])}
  keys = df[["method", "config", "adapter", "group"]].drop_duplicates()
  keys = keys.assign(o=keys["method"].map(order).fillna(99), a=(keys["group"] != "main").astype(int))
  return [tuple(r) for r in keys.sort_values(["o", "a", "config"])[["method", "config", "adapter"]].to_numpy()]


def proxy_heatmap(long_df, subset, path, scope):
  """Mappings x proxies on adjacent intervals (mean over the 7 intervals).

  Colour is scaled per column from its min to its max: these are descriptive proxies, so the
  colour shows position within a column, not better or worse."""
  ok = long_df[long_df["metric_class"].isin(["proxy", "diagnostic"]) & (long_df["status"] == "ok")
               & (long_df["row_subset"] == subset) & (long_df["horizon_steps"] == 1)]
  keys = mapping_order(ok)
  ids = [i for i, _ in HEATMAP_PROXIES]
  values = np.full((len(keys), len(ids)), np.nan)
  for r, (method, config, adapter) in enumerate(keys):
    sel = ok[(ok["method"] == method) & (ok["config"] == config) & (ok["adapter"] == adapter)]
    means = sel.groupby("metric_id")["value"].mean()
    values[r] = [means.get(i, np.nan) for i in ids]
  lo, hi = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
  scaled = (values - lo) / np.where(hi > lo, hi - lo, 1)

  fig, ax = plt.subplots(figsize=(1.15 * len(ids) + 3, 0.5 * len(keys) + 1.8))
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
  ax.set_title(f"{scope}: consistency proxies on adjacent days ({subset}, mean of 7), not trajectory accuracy.\n"
               "Colour: position within each column, not better or worse", loc="left", fontsize=9)
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)


def proxies_vs_horizon(long_df, subset, path, scope):
  """Each proxy against the horizon in days (mean over start intervals), one line per mapping."""
  rows = long_df[long_df["metric_class"].isin(["proxy", "diagnostic"]) & (long_df["row_subset"] == subset)]
  keys = mapping_order(rows)
  fig, axes = plt.subplots(3, 4, figsize=(18, 11))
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
        ax.plot(curve.index, curve.to_numpy(), label=mapping_label(method, config), **line_style(method, config))
    ax.set_title(title, loc="left")
    ax.set_xlabel("Horizon (days)")
    ax.set_xticks(range(1, 8))
    tidy(ax)
  legend_ax = axes.ravel()[-1]
  legend_ax.axis("off")
  handles, labels = axes.ravel()[0].get_legend_handles_labels()
  legend_ax.legend(handles, labels, loc="center left", frameon=False, title="Mapping")
  fig.suptitle(f"{scope}: consistency proxies vs horizon ({subset}; chained maps, mean over start days); "
               "not trajectory accuracy. Missing points: fewer than 2 sources with mass", x=0.01, ha="left")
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


def make_all(figures, long_df, matrix_df, names, scope):
  figures.mkdir(parents=True, exist_ok=True)
  for subset in ("own_eligible", "shared_eligible"):
    proxy_heatmap(long_df, subset, figures / f"proxy_heatmap_{subset}.png", scope)
    proxies_vs_horizon(long_df, subset, figures / f"proxies_vs_horizon_{subset}.png", scope)
  for name in names:
    domain_heatmaps(matrix_df, name, figures / f"domain_transition_{name.replace('/', '__')}.png")


def direct_predictions(summary, path):
  """W2 (scaled) and MMD² of the predicted states, by horizon: reconstruction (models fit on every day) against
  held-out forecast (models fit without E16.5, target E16.5), with the copy-forward baseline and the floor."""
  fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
  panels = [("DP02", "reconstruction", "Reconstruction: W2 / target spread"),
            ("DP03", "reconstruction", "Reconstruction: MMD²"),
            ("DP02", "forecast", "Held-out forecast to E16.5: W2 / target spread")]
  for ax, (metric, mode, title) in zip(axes, panels):
    sel = summary[(summary["metric_id"] == metric) & (summary["mode"] == mode)]
    for (method, variant), group in sel.groupby(["method", "variant"], sort=True):
      group = group.sort_values("horizon_steps")
      if method in METHOD_COLORS:
        style = dict(color=METHOD_COLORS[method], linestyle="-" if variant in ("euler1", "dopri5") else (0, (5, 2)),
                     linewidth=2, marker="o", markersize=4)
      elif method == "copy_forward":
        style = dict(color=TEXT_SECONDARY, linestyle="--", linewidth=1.5, marker="^", markersize=4)
      else:
        style = dict(color=CONTROL_COLOR, linestyle=":", linewidth=1.5, marker="", markersize=0)
      ax.plot(group["horizon_steps"], group["mean"], label=f"{method} · {variant}", **style)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Horizon (days)")
    ax.set_xticks(range(1, 8))
    tidy(ax)
  axes[0].legend(frameon=False, fontsize=8)
  fig.suptitle("Direct predictions of STORIES and stVCR before any matching (shared 20-PC space; lower = closer to the "
               "observed day). Population level only; the PCA/HVG basis includes E16.5", x=0.01, ha="left")
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)
