"""Evaluate the saved mappings of SOCS, STORIES, stVCR and moscot on the MOSTA mouse embryo atlas.

For every mapping (the native coupling of each method, plus the shared adapter on the predicted
states of STORIES and stVCR, plus the random control) and every horizon (adjacent intervals and
all chained ones), compute the descriptive proxies of proxies.py on two sets of source cells:

  own_eligible     the sources with mass in this mapping
  shared_eligible  the sources with mass in all six method mappings (head-to-head comparisons)

The spec's M01-M14 are not available (no independent ground truth) and M15 is excluded; both are
recorded in metric_availability.csv. Run after recompute_stvcr_states.py, in the benchmark env:

    uv run --frozen --no-sync --with matplotlib python python/evaluation/run_evaluation.py

See README.md for every choice and its reason.
"""

import argparse
import importlib.metadata
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import eval_config as cfg
import proxies as px
from adapter import adapter_blocks, load_stvcr_states
from couplings import adjacent_blocks, horizon_levels, validate_coupling
from method_helpers import load_common
from records import COLUMNS, REFERENCE_METRICS, availability_table, metric_row, summarise

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--trajectory_dir", default=str(cfg.TRAJECTORY_DIR))
parser.add_argument("--input", default=str(cfg.INPUT))
parser.add_argument("--stvcr_states", default=str(cfg.STVCR_STATES_DIR))
parser.add_argument("--outdir", default=str(cfg.OUT_DIR))
parser.add_argument("--accept_stvcr_warn", action="store_true", help="Use the stVCR states if their checks only warn.")
parser.add_argument("--no_figures", action="store_true")
args = parser.parse_args()

start_time = time.perf_counter()
trajectory_dir, outdir = Path(args.trajectory_dir), Path(args.outdir)
for sub in ["transition_matrices", "adapter", "figures", "logs"]:
  (outdir / sub).mkdir(parents=True, exist_ok=True)
common, task_common = load_common()

# ---- the input: one set of cells, features and labels for every mapping ----------------------

data = ad.read_zarr(args.input)
obs_names = data.obs_names.astype(str).to_numpy()
times = data.obs["time"].to_numpy(dtype=float)
labels = data.obs["label"].astype(str).to_numpy()
xy = np.asarray(data.obsm["spatial"], dtype=np.float64)  # sections side by side: use within-section distances only
pca50 = np.asarray(data.obsm["X_pca"], dtype=np.float64)
shared20, shared_scale = task_common.shared_expression(data, cfg.N_SHARED_PCS, np.ones(data.n_obs, bool))
validation = {"shared_scale": {"value": shared_scale, "stored": cfg.STORED_SHARED_SCALE,
                               "ok": abs(shared_scale - cfg.STORED_SHARED_SCALE) / cfg.STORED_SHARED_SCALE <= 1e-6}}

# ---- mappings ----------------------------------------------------------------------------------

mappings = {}  # name -> dict(method, config, adapter, role, seed, blocks or None, reason)
runs_rows, mass_rows = [], []
stories_states = None

for run in cfg.RUNS:
  name = f"{run.method}/{run.config}"
  path = trajectory_dir / run.folder / "celltransition.anndata.zarr"
  out = ad.read_zarr(path)
  coupling = sp.csr_matrix(out.obsp["coupling"])
  check = validate_coupling(coupling, out.obs_names, obs_names, times, out.obs["t_next"])
  validation[name] = check
  method_uns = json.loads(out.uns[run.method]) if run.method in out.uns else {}
  params = method_uns.get("params", {})
  seed = params.get("seed", 0 if run.method == "random_transition" else None)
  mappings[name] = dict(method=run.method, config=run.config, adapter=cfg.NO_ADAPTER, role=run.role, seed=seed,
                        blocks=adjacent_blocks(coupling, times) if check["ok"] else None,
                        reason=None if check["ok"] else f"coupling failed validation: {check['errors']}")
  runs_rows.append(dict(name=name, method=run.method, config=run.config, adapter=cfg.NO_ADAPTER, role=run.role,
                        source=str(path), seed=seed, validation_ok=check["ok"], nnz=int(coupling.nnz),
                        params=json.dumps(params, default=str)))
  row_info = pd.DataFrame({"name": name, "cell": obs_names, "time": times,
                           "row_mass": np.asarray(coupling.sum(axis=1)).ravel()})
  for column in ["coupling_mass_kept", "socs_row_mass", "socs_hill1", "moscot_row_mass", "stvcr_growth"]:
    if column in out.obs:
      row_info[column] = out.obs[column].to_numpy(dtype=float)
  mass_rows.append(row_info)
  if run.method == "stories":
    stories_states = np.asarray(out.obsm["stories_X_pred"], dtype=np.float64)

# predicted states for the shared adapter
states = {"stories": (stories_states, None)}
stvcr_report_path = Path(args.stvcr_states) / "stvcr_states_report.json"
if stvcr_report_path.exists():
  stvcr_report = json.loads(stvcr_report_path.read_text())
  validation["stvcr_states"] = {"status": stvcr_report["status"], "checks": stvcr_report["checks"]}
  usable = stvcr_report["status"] == "pass" or (stvcr_report["status"] == "warn" and args.accept_stvcr_warn)
  if usable:
    x_pred, growth = load_stvcr_states(Path(args.stvcr_states) / "stvcr_states.npz", obs_names)
    states["stvcr"] = (x_pred, growth)
  else:
    states["stvcr"] = (None, f"recomputed stVCR states did not pass their checks (status {stvcr_report['status']})")
else:
  states["stvcr"] = (None, "no recomputed stVCR states: run recompute_stvcr_states.py first")

adapter_records = {}
last_time = times.max()
for method in cfg.ADAPTER_METHODS:
  name = f"{method}/{cfg.ADAPTER_CONFIG}"
  x_pred, extra = states[method]
  entry = dict(method=method, config=cfg.ADAPTER_CONFIG, adapter=cfg.ADAPTER_ID, role="method",
               seed=mappings[f"{method}/native"]["seed"], blocks=None, reason=None)
  if x_pred is None:
    entry["reason"] = extra
  else:
    finite_rows = np.isfinite(x_pred).all(axis=1)
    if not finite_rows[times < last_time].all():
      entry["reason"] = "predicted states have NaN or inf before the last timepoint"
    else:
      blocks, records = adapter_blocks(x_pred, shared20, times)
      entry["blocks"] = blocks
      adapter_records[name] = records
      arrays = {}
      for block in blocks:
        arrays[f"T_{block.t0:g}_{block.t1:g}"] = block.T
        arrays[f"P_{block.t0:g}_{block.t1:g}"] = block.P
      np.savez_compressed(outdir / "adapter" / f"{method}_blocks.npz", **arrays)
      if method == "stvcr":
        # native growth weights are kept apart; the adapter uses uniform marginals
        mass_rows.append(pd.DataFrame({"name": name, "cell": obs_names, "time": times, "stvcr_growth": extra}))
  mappings[name] = entry
  runs_rows.append(dict(name=name, method=method, config=cfg.ADAPTER_CONFIG, adapter=cfg.ADAPTER_ID, role="method",
                        source="stories_X_pred" if method == "stories" else str(args.stvcr_states),
                        seed=entry["seed"], validation_ok=entry["reason"] is None, nnz=None,
                        params=json.dumps({"adapter": cfg.ADAPTER_ID, "space": f"X_pca[:, :{cfg.N_SHARED_PCS}] / {shared_scale:.6f}"})))
(outdir / "adapter" / "adapter_params.json").write_text(json.dumps(adapter_records, indent=2, default=str))

# ---- proxies on every horizon ------------------------------------------------------------------

UNITS = {
  "PX01": "correlation", "PX02": "correlation", "PX03": "fraction", "PX04": "R^2",
  "PX05": "X_pca units^2 (50 PCs)", "PX06": "X_pca units^2 (50 PCs)", "PX07": "shared-space units^2 (20 PCs / scale)",
  "PX08": "fraction of row mass", "PX09": "effective number of labels", "PX10": "effective number of labels",
  "PX11": "effective number of labels", "PX12": "effective number of labels",
}
NAMES = {
  "PX01": "geometry_corr_pearson_proxy", "PX02": "geometry_corr_spearman_proxy",
  "PX03": "neighborhood_preservation_knn_proxy", "PX04": "similarity_transform_r2_proxy",
  "PX05": "expression_change_proxy", "PX06": "expression_change_source_equal_proxy",
  "PX07": "expression_change_shared20_proxy", "PX08": "same_label_mass_proxy",
  "PX09": "domain_coherence_forward_mean_proxy", "PX10": "domain_coherence_forward_median_proxy",
  "PX11": "domain_coherence_reverse_mean_proxy", "PX12": "domain_coherence_reverse_median_proxy",
}


def proxy_values(P, src, tgt):
  """Every proxy of a block restricted to sources with mass: {id: (value or None, reason)}."""
  src_xy, bary_xy = xy[src], px.barycentres(P, xy[tgt])
  geo = px.geometry_correlation(src_xy, bary_xy, cfg.MAX_PAIRS, cfg.PAIR_SEED)
  knn, k = px.knn_overlap(src_xy, bary_xy, cfg.KNN_K)
  ex50 = px.expression_change(P, pca50[src], pca50[tgt])
  ex20 = px.expression_change(P, shared20[src], shared20[tgt])
  same, absent = px.same_label_mass(P, labels[src], labels[tgt])
  S, _, _, _, _ = px.domain_matrices(P, labels[src], labels[tgt])
  forward, reverse = px.domain_coherence(S)
  forward = [v for v in forward if v is not None]
  reverse = [v for v in reverse if v is not None]
  return {
    "PX01": (geo["pearson"], geo["reason"]),
    "PX02": (geo["spearman"], geo["reason"]),
    "PX03": (knn, f"k={k}; chance level k/(n-1) = {k / max(len(src) - 1, 1):.3f}"),
    "PX04": (px.similarity_r2(src_xy, bary_xy), None),
    "PX05": (ex50["mass_weighted"], None),
    "PX06": (ex50["source_equal"], None),
    "PX07": (ex20["mass_weighted"], None),
    "PX08": (same, f"{absent} sources carry a label absent among the targets"),
    "PX09": (float(np.mean(forward)) if forward else None, f"{len(forward)} source labels"),
    "PX10": (float(np.median(forward)) if forward else None, f"{len(forward)} source labels"),
    "PX11": (float(np.mean(reverse)) if reverse else None, f"{len(reverse)} target labels"),
    "PX12": (float(np.median(reverse)) if reverse else None, f"{len(reverse)} target labels"),
  }


def proxy_rows(entry, block, rows, subset):
  """metrics_long rows of one block, evaluated on the sources selected by `rows`."""
  mass = block.row_mass
  evaluated = rows & (mass > 0)
  base = dict(
    method=entry["method"], config=entry["config"], seed=entry["seed"], sample_id=cfg.SAMPLE_ID,
    source_time=block.t0, target_time=block.t1, horizon_steps=block.n_steps, elapsed_time=block.t1 - block.t0,
    direction="descriptive", reference_type="none (descriptive proxy)", n_eligible=int(rows.sum()),
    n_evaluated=int(evaluated.sum()), coverage=float(evaluated.sum() / len(mass)),
    retained_mass=float(mass.mean()), adapter=entry["adapter"], row_subset=subset, metric_class="proxy",
  )
  if evaluated.sum() < 2:
    reason = "fewer than 2 source cells with mass in this subset"
    return [metric_row(**base, metric_id=i, metric_name=NAMES[i], units=UNITS[i], status="not_available", reason=reason)
            for i in NAMES]
  values = proxy_values(block.P[evaluated], block.src[evaluated], block.tgt)
  rows_out = []
  for metric_id, (value, reason) in values.items():
    ok = value is not None and np.isfinite(value)
    rows_out.append(metric_row(**base, metric_id=metric_id, metric_name=NAMES[metric_id], units=UNITS[metric_id],
                               value=float(value) if ok else None, status="ok" if ok else "not_available",
                               reason=reason))
  return rows_out


def domain_tables(name, block, start):
  """The domain transition matrices of a block over all its sources, in long format."""
  S, M, rows, cols, n_src = px.domain_matrices(block.P, labels[block.src], labels[block.tgt])
  forward, reverse = px.domain_coherence(S)
  base = dict(name=name, start=start, horizon_steps=block.n_steps, source_time=block.t0, target_time=block.t1)
  matrix = [dict(**base, source_label=a, target_label=b, mass=S[i, j], source_equal=M[i, j], n_source_label=int(n_src[i]))
            for i, a in enumerate(rows) for j, b in enumerate(cols) if S[i, j] > 0]
  coherence = [dict(**base, direction="forward", label=a, n_cells=int(n_src[i]), value=forward[i]) for i, a in enumerate(rows)]
  coherence += [dict(**base, direction="reverse", label=b, n_cells=int((labels[block.tgt] == b).sum()), value=reverse[j])
                for j, b in enumerate(cols)]
  return matrix, coherence


available = {name: e for name, e in mappings.items() if e["blocks"] is not None}
methods_for_shared = [name for name, e in available.items() if e["role"] == "method"]
long_rows, matrix_rows, coherence_rows = [], [], []

# chain every mapping one horizon at a time, all in step, so the shared subset is known per horizon
levels = {name: horizon_levels(e["blocks"]) for name, e in available.items()}
n_intervals = len(next(iter(available.values()))["blocks"])
for _ in range(n_intervals):
  current = {name: next(gen) for name, gen in levels.items()}  # name -> (h, maps)
  h = next(iter(current.values()))[0]
  for start in range(n_intervals - h + 1):
    blocks = {name: maps[start] for name, (_, maps) in current.items()}
    shared = np.logical_and.reduce([blocks[name].row_mass > 0 for name in methods_for_shared])
    for name, block in blocks.items():
      entry = available[name]
      long_rows += proxy_rows(entry, block, block.row_mass > 0, "own_eligible")
      long_rows += proxy_rows(entry, block, shared, "shared_eligible")
      matrix, coherence = domain_tables(name, block, start)
      matrix_rows += matrix
      coherence_rows += coherence
  print(f"horizon {h}: done", flush=True)

# mappings that could not be built, and the reference metrics that cannot be computed
for name, entry in mappings.items():
  if entry["blocks"] is None:
    for metric_id in NAMES:
      long_rows.append(metric_row(method=entry["method"], config=entry["config"], seed=entry["seed"], sample_id=cfg.SAMPLE_ID,
                                  metric_id=metric_id, metric_name=NAMES[metric_id], units=UNITS[metric_id],
                                  direction="descriptive", adapter=entry["adapter"], metric_class="proxy",
                                  status="not_available", reason=entry["reason"]))
  if entry["role"] == "method":
    for metric_id, metric_name, direction, reference, blocker in REFERENCE_METRICS:
      long_rows.append(metric_row(method=entry["method"], config=entry["config"], seed=entry["seed"], sample_id=cfg.SAMPLE_ID,
                                  metric_id=metric_id, metric_name=metric_name, direction=direction,
                                  reference_type=reference, adapter=entry["adapter"], metric_class="reference_metric",
                                  status="not_available", reason=blocker))

# ---- cross-check against python/metrics/celltransition.py ---------------------------------------

# its transition_accuracy is the same-label share pooled over every source with mass
cross_check = {}
for run in cfg.RUNS:
  name = f"{run.method}/{run.config}"
  score_path = trajectory_dir / run.folder / "celltransition.score.json"
  if name not in available or not score_path.exists():
    continue
  score = json.loads(score_path.read_text())
  saved_value = dict(zip(score["metric_ids"], score["metric_values"])).get("transition_accuracy")
  shares = []
  for block in available[name]["blocks"]:
    mass = block.row_mass
    has = mass > 0
    same = (block.P * (labels[block.src][:, None] == labels[block.tgt][None, :])).sum(axis=1)
    shares.append(same[has] / mass[has])
  pooled = float(np.concatenate(shares).mean())
  cross_check[name] = {"pooled_same_label": pooled, "saved_transition_accuracy": saved_value,
                       "abs_diff": abs(pooled - saved_value) if saved_value is not None else None}
validation["same_label_vs_transition_accuracy"] = cross_check

# ---- outputs ----------------------------------------------------------------------------------

long_df = pd.DataFrame(long_rows, columns=COLUMNS)
long_df.to_csv(outdir / "metrics_long.csv", index=False)
summary_df = summarise(long_df)
summary_df.to_csv(outdir / "metrics_summary.csv", index=False)
availability_table().to_csv(outdir / "metric_availability.csv", index=False)
matrix_df = pd.DataFrame(matrix_rows)
matrix_df.to_csv(outdir / "transition_matrices" / "domain_transition_long.csv", index=False)
for name in available:
  adjacent = matrix_df[(matrix_df["name"] == name) & (matrix_df["horizon_steps"] == 1)]
  for (t0, t1), group in adjacent.groupby(["source_time", "target_time"]):
    wide = group.pivot(index="source_label", columns="target_label", values="source_equal").fillna(0.0)
    wide.to_csv(outdir / "transition_matrices" / f"{name.replace('/', '__')}__{t0:g}-{t1:g}.csv")
pd.DataFrame(coherence_rows).to_csv(outdir / "domain_coherence_per_label.csv", index=False)
pd.concat(mass_rows, ignore_index=True).to_csv(outdir / "mapping_masses_rows.csv", index=False)
pd.DataFrame(runs_rows).to_csv(outdir / "runs.csv", index=False)
(outdir / "validation_report.json").write_text(json.dumps(validation, indent=2, default=str))

if not args.no_figures:
  import figures

  figures.make_all(outdir, long_df, matrix_df, list(available))


def git(*cmd):
  return subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=cfg.REPO).stdout.strip()


log = {
  "command": sys.argv,
  "git_head": git("rev-parse", "HEAD"),
  "git_branch": git("branch", "--show-current"),
  "git_dirty": bool(git("status", "--porcelain")),
  "python": platform.python_version(),
  "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "anndata", "scipy", "pot", "matplotlib")},
  "seconds": round(time.perf_counter() - start_time, 1),
  "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3),
  "label": "evaluation runtime (not method runtime)",
}
with open(outdir / "commands.log", "a") as f:
  f.write(json.dumps(log) + "\n")
print(json.dumps({"rows": len(long_df), "seconds": log["seconds"], "validation_ok": {
  k: v.get("ok", v.get("status")) for k, v in validation.items() if isinstance(v, dict)}}, indent=2, default=str))
