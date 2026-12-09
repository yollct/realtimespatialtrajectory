"""Direct predictions of STORIES and stVCR, before any matching (benchmark env).

STORIES and stVCR predict where a population of bins goes. This compares the predicted states of day s pushed to
day t with the observed states of day t, as populations (no cell correspondence), in the shared 20-PC space
X_pca[:, :20] / 32.158 the two methods work in:

  DP01  W2: exact 2-Wasserstein distance (ot.emd2, squared Euclidean)
  DP02  DP01 / RMS spread of the observed day t (python/metrics/extrapolation.py's w_expression)
  DP03  unbiased squared MMD, mean of Gaussian kernels at 0.5, 1, 2 x one global sigma
  DP04  W2 at half size (10 seeded splits); compare with the split-half floor of the observed day

  analysis population_reconstruction  models fit on every day (the target day was seen in training)
           heldout_forecast           models fit without E16.5, target E16.5 (the PCA/HVG basis still includes
                                      E16.5, so this is not a fully clean forecast)

Baselines: copy_forward (day s itself as the prediction of day t) and split_half_floor (two halves of day t).
SOCS and moscot predict no states: not_applicable. Weights: stVCR's growth weights (normalised), STORIES uniform.

    uv run --frozen --no-sync --with matplotlib python python/evaluation/run_direct_predictions.py
"""

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import distribution_metrics as dm
import eval_config as cfg
from method_helpers import load_common
from records import DIRECT_METRICS, FORECAST, RECONSTRUCTION

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default=str(cfg.INPUT))
parser.add_argument("--outdir", default=str(cfg.OUT_DIR))
parser.add_argument("--no_figures", action="store_true")
args = parser.parse_args()

start_time = time.perf_counter()
outdir = Path(args.outdir)
(outdir / "figures").mkdir(parents=True, exist_ok=True)
common, task_common = load_common()
data = ad.read_zarr(args.input)
obs_names = data.obs_names.astype(str).to_numpy()
times = data.obs["time"].to_numpy(dtype=float)
days = np.unique(times)
x_obs, scale = task_common.shared_expression(data, cfg.N_SHARED_PCS, np.ones(data.n_obs, bool))
x_obs = np.asarray(x_obs, dtype=np.float64)
sigma = dm.global_sigma(x_obs)
NAMES = {m[0]: m[1] for m in DIRECT_METRICS}
UNITS = {m[0]: m[2] for m in DIRECT_METRICS}
report = {"sigma": sigma, "mmd_scales": dm.MMD_SCALES, "scale": scale, "checks": {}}


def day(t):
  return np.flatnonzero(np.isclose(times, t))


# ---- the predictions ---------------------------------------------------------------------------

predictions = []  # dict(method, variant, model, s, t, X, logw or None, src)
stories_report = json.loads((cfg.STORIES_FGW_DIR / "stories_fgw_report.json").read_text())
report["checks"]["stories_states"] = stories_report["status"]
if stories_report["status"] in ("pass", "warn"):
  npz = np.load(cfg.STORIES_FGW_DIR / "stories_states.npz")
  assert list(npz["obs_names"]) == list(obs_names)
  for key in npz.files:
    parts = key.split("__")
    if len(parts) == 4:
      model, variant, s, t = parts[0], parts[1], float(parts[2]), float(parts[3])
      predictions.append(dict(method="stories", variant=variant, model=model, s=s, t=t, X=npz[key], logw=None, src=day(s)))

stvcr_report = json.loads((cfg.STVCR_STATES_DIR / "stvcr_states_report.json").read_text())
stvcr_direct = stvcr_report.get("direct", {})
report["checks"]["stvcr_direct_states"] = stvcr_direct.get("status", "missing")
if stvcr_direct.get("status") == "pass":
  npz = np.load(cfg.STVCR_STATES_DIR / "stvcr_direct_states.npz")
  assert list(npz["obs_names"]) == list(obs_names)
  for key in npz.files:
    parts = key.split("__")
    if len(parts) == 4 and parts[1] == "dopri5":
      model, variant, s, t = parts[0], parts[1], float(parts[2]), float(parts[3])
      predictions.append(dict(method="stvcr", variant=variant, model=model, s=s, t=t, X=npz[key],
                              logw=npz[f"logw__{model}__{s:g}__{t:g}"], src=npz[f"src__{model}__{s:g}"]))

# ---- metrics -----------------------------------------------------------------------------------

rows = []


def add(method, variant, model, s, t, values, **extra):
  analysis = RECONSTRUCTION if model in ("celltransition", "baseline") else FORECAST
  mode = "forecast" if model == "extrapolation" or extra.pop("forecast_row", False) else "reconstruction"
  steps = int(round((t - s) / (days[1] - days[0])))
  for metric_id, value in values.items():
    ok = value is not None and np.isfinite(value)
    rows.append(dict(method=method, variant=variant, model=model, analysis=analysis if mode == "reconstruction" else FORECAST,
                     mode=mode, source_time=s, target_time=t, horizon_steps=steps, metric_id=metric_id,
                     metric_name=NAMES[metric_id], units=UNITS[metric_id], value=float(value) if ok else None,
                     status="ok" if ok else "not_available", **extra))


spreads = {t: dm.rms_spread(x_obs[day(t)]) for t in days}
floors = {}
for p in predictions:
  X, Y = np.asarray(p["X"], dtype=np.float64), x_obs[day(p["t"])]
  finite = np.isfinite(X).all(axis=1)
  if p["logw"] is not None:
    logw = np.asarray(p["logw"], dtype=np.float64)[finite]
    w = np.exp(logw - logw.max())
    retained = float(np.exp(logw).mean())
  else:
    w, retained = np.ones(finite.sum()), 1.0
  X = X[finite]
  w2 = dm.w2(X, Y, a=w)
  half, floor = dm.w2_matched(X, Y, a=w)
  floors[p["t"]] = floor
  add(p["method"], p["variant"], p["model"], p["s"], p["t"],
      {"DP01": w2, "DP02": w2 / spreads[p["t"]], "DP03": dm.mmd2(X, Y, sigma, a=w), "DP04": half},
      n_pred=int(len(X)), n_obs=len(Y), ess=dm.ess(w), coverage=float(finite.mean()), retained_mass=retained,
      reason=None)
print(f"{len(predictions)} predictions scored in {time.perf_counter() - start_time:.0f}s", flush=True)

# baselines: the source day as the prediction (no dynamics), and two halves of the target day
for s in days[:-1]:
  for t in days[days > s]:
    X, Y = x_obs[day(s)], x_obs[day(t)]
    w2 = dm.w2(X, Y)
    half, floor = dm.w2_matched(X, Y)
    values = {"DP01": w2, "DP02": w2 / spreads[t], "DP03": dm.mmd2(X, Y, sigma), "DP04": half}
    extra = dict(n_pred=len(X), n_obs=len(Y), ess=float(len(X)), coverage=1.0, retained_mass=1.0,
                 reason="baseline: the observed source day, unchanged")
    add("copy_forward", "observed", "baseline", s, t, dict(values), **extra)
    floor_extra = dict(n_pred=len(Y) // 2, n_obs=len(Y) // 2, ess=float(len(Y) // 2), coverage=1.0, retained_mass=1.0,
                       reason="floor: half of the observed target day vs the other half (DP04 only)")
    add("split_half_floor", "observed", "baseline", s, t, {"DP04": floor}, **floor_extra)
    if np.isclose(t, days[-1]):
      add("copy_forward", "observed", "baseline", s, t, dict(values), forecast_row=True, **extra)
      add("split_half_floor", "observed", "baseline", s, t, {"DP04": floor}, forecast_row=True, **floor_extra)

for method in ("socs", "moscot"):
  for metric_id in NAMES:
    rows.append(dict(method=method, variant="native", model=None, analysis=None, mode=None, metric_id=metric_id,
                     metric_name=NAMES[metric_id], units=UNITS[metric_id], value=None, status="not_applicable",
                     reason="the method predicts no states, only a coupling between observed days"))

long_df = pd.DataFrame(rows)
long_df.to_csv(outdir / "direct_predictions_long.csv", index=False)
ok = long_df[long_df["status"] == "ok"]
summary = (ok.groupby(["method", "variant", "model", "analysis", "mode", "metric_id", "metric_name", "horizon_steps"])
           .agg(mean=("value", "mean"), sd=("value", "std"), n=("value", "size"), min=("value", "min"), max=("value", "max"),
                mean_coverage=("coverage", "mean"), min_coverage=("coverage", "min"),
                mean_retained_mass=("retained_mass", "mean"), min_ess=("ess", "min"))
           .reset_index())
summary.to_csv(outdir / "direct_predictions_summary.csv", index=False)

# ---- cross-check with the team's extrapolation metric (w_expression) ----------------------------

# 1. the saved E16.5 predictions with the saved weights must give exactly the saved w_expression
# 2. our recomputed one-day forecast gives nearly the same (CPU vs the GPU of the run)
cross = {}
for method in ("stories", "stvcr"):
  folder = cfg.TRAJECTORY_DIR / method
  saved = ad.read_zarr(folder / "extrapolation.anndata.zarr")
  score = json.loads((folder / "extrapolation.score.json").read_text())
  w_expression = dict(zip(score["metric_ids"], score["metric_values"]))["w_expression"]
  Y = x_obs[day(days[-1])]
  ours_saved = dm.w2(np.asarray(saved.obsm["X_pred"], dtype=np.float64), Y, a=saved.obs["weight"].to_numpy(dtype=float)) / spreads[days[-1]]
  sel = ok[(ok["method"] == method) & (ok["mode"] == "forecast") & (ok["metric_id"] == "DP02") & (ok["horizon_steps"] == 1)
           & ok["variant"].isin(["euler1", "dopri5"])]
  cross[method] = {"saved_w_expression": w_expression, "dp02_on_saved_prediction": ours_saved,
                   "abs_diff_saved": abs(ours_saved - w_expression),
                   "dp02_recomputed_forecast": float(sel["value"].iloc[0]) if len(sel) else None}
  report["checks"][f"{method}_reproduces_w_expression"] = "pass" if abs(ours_saved - w_expression) <= 1e-6 else "fail"
report["w_expression_cross_check"] = cross
report["seconds"] = round(time.perf_counter() - start_time, 1)
(outdir / "direct_predictions_report.json").write_text(json.dumps(report, indent=2, default=str))

if not args.no_figures:
  import figures

  figures.direct_predictions(summary, outdir / "figures" / "direct_predictions.png")
print(json.dumps({"rows": len(long_df), "checks": report["checks"], "cross_check": cross, "seconds": report["seconds"]},
                 indent=2, default=str))
