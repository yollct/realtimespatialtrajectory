"""Funky heatmap of the trajectory scores: one row per method, one column per metric, grouped
by task, with a per-task overall score.

Every metric is turned into a 0-1 score where 1 is best before it is drawn:
  - most metrics: min-max over the methods shown, flipped when lower is better;
  - descendant_distance_*: placed between the method's own bounds,
      1 - (score - lower) / (upper - lower), clipped to 0-1,
    so 1 means as tight as a group of that size can be and 0 means no closer than chance;
  - effective_descendants is descriptive: printed, not scored.
Circle size and color show the 0-1 score; the printed number is the raw metric. A dash marks
a task the method does not run. Overall = mean of the 0-1 scores of a task.

  uv run python python/plot_funky_heatmap.py \\
    --scores output/python_quick/trajectory/scores.csv \\
    --output output/python_quick/trajectory/funky_heatmap.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--scores", required=True, help="trajectory/scores.csv written by run_benchmark.py")
parser.add_argument("--output", required=True, help="Image path; the extension picks the format (png, pdf, svg).")
args = parser.parse_args()

CONTROLS = {"random_transition", "true_cells"}  # oracle_label, oracle_spatial disabled for now
# (task, metric, label, kind): kind is "higher", "lower", "bounded" (descendant distance) or "info"
COLUMNS = [
  ("celltransition", "transition_accuracy_mapped", "Mapped\naccuracy", "higher"),
  # ("celltransition", "neighborhood_similarity", "Neighborhood\nsimilarity", "higher"),  # disabled for now
  ("celltransition", "mapped_descendants", "Mapped\ndescendants", "higher"),
  ("celltransition", "descendant_distance_X_pca", "Desc. dist.\nPCA", "bounded"),
  ("celltransition", "descendant_distance_X_spatial", "Desc. dist.\nspatial", "bounded"),
  ("celltransition", "descendant_distance_pseudotime", "Desc. dist.\npseudotime", "bounded"),
  ("celltransition", "effective_descendants", "Effective\ndescendants", "info"),
  ("extrapolation", "w_expression", "W2\nexpression", "lower"),
  ("extrapolation", "w_spatial", "W2\nspatial", "lower"),
  ("extrapolation", "w_joint", "W2\njoint", "lower"),
  ("extrapolation", "composition", "Composition", "lower"),
]
TASK_TITLES = {"celltransition": "Cell transition", "extrapolation": "Extrapolation (held-out last day)"}

# reference palette: sequential blue ramp, text inks, surface
RAMP = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK2, MUTED, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
BAR = "#257de0"

scores = pd.read_csv(args.scores)
wide = scores.pivot_table(index="method_id", columns="metric_id", values="metric_value", aggfunc="first")
tasks_of = scores.groupby("method_id")["task_id"].agg(set)


def scaled(metric, kind):
  """0-1 score per method (1 best), NaN where missing."""
  if metric not in wide:
    return pd.Series(np.nan, index=wide.index)
  v = wide[metric].astype(float)
  if kind == "bounded":
    lo, hi = wide.get(f"{metric}_lower"), wide.get(f"{metric}_upper")
    if lo is not None and hi is not None:
      span = (hi - lo).where((hi - lo) > 1e-12)
      return (1 - (v - lo) / span).clip(0, 1)
    kind = "lower"
  lo, hi = v.min(), v.max()
  s = (v - lo) / (hi - lo) if hi > lo else v * 0 + 1.0
  return 1 - s if kind == "lower" else s


columns = [c for c in COLUMNS if c[1] in wide]
score01 = {c[1]: scaled(c[1], c[3]) for c in columns if c[3] != "info"}
task_ids = list(dict.fromkeys(c[0] for c in columns))
overall = {
  t: pd.DataFrame({m: score01[m] for (tt, m, _, k) in columns if tt == t and k != "info"}).mean(axis=1, skipna=True)
  for t in task_ids
}
for t in task_ids:  # no overall for a method that does not run the task
  overall[t][[m for m in wide.index if t not in tasks_of[m]]] = np.nan

# rows: methods first (best celltransition overall on top), then controls
methods = sorted((m for m in wide.index if m not in CONTROLS), key=lambda m: -np.nan_to_num(overall[task_ids[0]][m], nan=-1))
rows = methods + sorted(m for m in wide.index if m in CONTROLS)

# layout, in cell units: name column, then per task its metric columns plus an overall bar column
name_w, cell, bar_w, gap = 4.6, 1.0, 2.0, 0.6
x, xs, blocks = name_w, {}, []
for t in task_ids:
  start = x
  x += bar_w + 0.8
  xs[("overall", t)] = start
  for c in columns:
    if c[0] == t:
      xs[c[1]] = x
      x += cell
  blocks.append((t, start, x))
  x += gap
width = x
n = len(rows)
header_h = 3.8

fig, ax = plt.subplots(figsize=(width * 0.62, (n + header_h + 1.6) * 0.62))
ax.set_xlim(0, width)
ax.set_ylim(n + 1.6, -header_h)
ax.axis("off")
fig.patch.set_facecolor(SURFACE)

# zebra rows and the line between methods and controls
for i, m in enumerate(rows):
  if i % 2 == 0:
    ax.add_patch(plt.Rectangle((0, i), width - gap, 1, color="#f5f5f5", lw=0, zorder=0))
  ax.text(0.15, i + 0.5, m + ("  (control)" if m in CONTROLS else ""), va="center", ha="left", fontsize=10,
          color=INK2 if m in CONTROLS else INK, style="italic" if m in CONTROLS else "normal")
if methods and len(rows) > len(methods):
  ax.plot([0, width - gap], [len(methods), len(methods)], color=INK2, lw=0.8, zorder=1)

for t, x0, x1 in blocks:
  # task header band
  ax.add_patch(FancyBboxPatch((x0 + 0.05, -header_h), x1 - x0 - 0.1, 0.6, boxstyle="round,pad=0,rounding_size=0.12",
                              color="#e8f1fc", lw=0))
  ax.text((x0 + x1) / 2, -header_h + 0.3, TASK_TITLES.get(t, t), ha="center", va="center", fontsize=10.5,
          fontweight="bold", color=INK)
  # overall bars
  bx = xs[("overall", t)]
  ax.text(bx + 0.05, -0.2, "Overall", ha="left", va="bottom", fontsize=9, color=INK, fontweight="bold")
  for i, m in enumerate(rows):
    v = overall[t].get(m, np.nan)
    if np.isfinite(v):
      ax.add_patch(FancyBboxPatch((bx + 0.05, i + 0.28), max(v * bar_w, 0.04), 0.44,
                                  boxstyle="round,pad=0,rounding_size=0.08", color=BAR, lw=0, zorder=2))
      ax.text(bx + 0.1 + v * bar_w, i + 0.5, f"{v:.2f}", va="center", ha="left", fontsize=8, color=INK, zorder=3)
    else:
      ax.text(bx + 0.1, i + 0.5, "–", va="center", ha="left", fontsize=9, color=INK2)

# metric columns
for task, metric, label, kind in columns:
  cx = xs[metric] + cell / 2
  arrow = {"higher": " ↑", "lower": " ↓", "bounded": " ↓", "info": ""}[kind]
  ax.text(cx - 0.1, -0.2, label.replace("\n", " ") + arrow, ha="left", va="bottom", fontsize=8.5, color=INK, rotation=45,
          rotation_mode="anchor")
  for i, m in enumerate(rows):
    raw = wide.at[m, metric] if metric in wide else np.nan
    if task not in tasks_of[m] or not np.isfinite(raw):
      ax.text(cx, i + 0.5, "–", ha="center", va="center", fontsize=9, color=INK2)
      continue
    if kind == "info":
      ax.text(cx, i + 0.5, f"{raw:.2f}", ha="center", va="center", fontsize=8.5, color=INK)
      continue
    s = score01[metric][m]
    s = 0.0 if not np.isfinite(s) else float(s)
    ax.add_patch(Circle((cx, i + 0.4), 0.08 + 0.22 * s, facecolor=RAMP(s), edgecolor=SURFACE, lw=1.0, zorder=2))
    ax.text(cx, i + 0.93, f"{raw:.3g}", ha="center", va="bottom", fontsize=6.5, color=INK2, zorder=3)

# legend: circle size/color scale and the scaling rules
ly = n + 0.5
ax.text(0.15, ly + 0.1, "Score (1 = best)", va="center", fontsize=8.5, color=INK)
for j, s in enumerate([0, 0.25, 0.5, 0.75, 1.0]):
  lx = 2.6 + j * 0.75
  ax.add_patch(Circle((lx, ly + 0.1), 0.08 + 0.22 * s, facecolor=RAMP(s), edgecolor=SURFACE, lw=1.0))
  ax.text(lx, ly + 0.65, f"{s:g}", ha="center", va="center", fontsize=7.5, color=INK2)
ax.text(6.6, ly + 0.1,
        "Number under a circle: raw metric.  Desc. dist.: placed between the method's own tightest (1) and "
        "random (0) bounds.\nOther metrics: min-max over the methods shown.  Overall: mean score of the task.  "
        "– : not run or not available.", va="center", fontsize=7.5, color=INK2)

fig.savefig(args.output, dpi=200, bbox_inches="tight", facecolor=SURFACE)
print(f"Wrote {args.output}")
