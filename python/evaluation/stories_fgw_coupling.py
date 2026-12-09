"""STORIES coupling by the paper's own procedure, from the saved model (no retraining).

STORIES learns a potential J; a bin moves by the gradient flow dx/dt = -grad J(x). Training integrates it with one
forward-Euler step per interval (tau = 1 day) and scores the prediction with fused Gromov-Wasserstein (FGW) against
the next day's bins. The package has no coupling utility; the paper extracts one in
cantinilab/stories_reproducibility notebooks/mouse_quadratic_matching.ipynb: push every bin of day t one step, then
solve one balanced, uniform, non-debiased FGW problem against the observed bins of day t+1, the spatial term
comparing distances within the source section with distances within the target section.

This script does exactly that, with the settings the benchmark run trained with, and takes the plan from the
package's own loss function (stories.loss.quadratic_loss, debias=False) by recording its solver output.

  stories/fgw        main: one Euler step of tau = 1 day, as trained
  stories/fgw_ode10  supplementary: the same flow with 10 Euler sub-steps of 0.1 day

It also writes the pushed states for the direct-prediction metrics: every start day pushed to every later day,
by the model trained on all days (reconstruction) and by the model trained without E16.5 (forecast to E16.5).

Run in the stories environment (tools/envs/stories), CPU or GPU:

  tools/envs/stories/bin/python python/evaluation/stories_fgw_coupling.py            # full run
  tools/envs/stories/bin/python python/evaluation/stories_fgw_coupling.py --self_test

Never calls stories.tools.default_checkpoint_manager or SpaceTime.fit with a path: both erase the folder. The
checkpoints are hashed, copied, and restored read-only from the copy. Exit code 0 pass, 2 warn, 1 fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_config as cfg  # noqa: E402
from method_helpers import load_method  # noqa: E402

CHECKPOINTS = {"celltransition": ("stories_celltransition_ckpt", 5364), "extrapolation": ("stories_extrap_16.5_ckpt", 3396)}
QUADRATIC_WEIGHT = 1e-3  # the run's quadratic_weight (uns['stories']['params']); the package default is 5e-3
EPSILON = 0.01
GW_KWDS = {"threshold": 1e-3, "epsilon": EPSILON, "relative_epsilon": False}  # stories/loss.py:118
VARIANTS = {"euler1": 1, "ode10": 10}  # Euler sub-steps per day
# The saved values were computed on GPU, whose float32 matmuls run in TF32 (about 1e-3 relative): they agree with
# each other only to that level (stories_X_pred against X + stories_velocity). A recompute passes when it is as
# close to them as they are to each other (twice that gap), warns up to 5e-3 and fails beyond.
RESTORE_WARN = 5e-3


def sha256_tree(folder):
  """sha256 of every file under folder, by relative path."""
  return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def worst(*statuses):
  order = {"pass": 0, "warn": 1, "fail": 2}
  return max(statuses, key=order.get)


def graded(value, tol):
  return "pass" if value <= tol["pass"] else "warn" if value <= tol["warn"] else "fail"


class Recorder:
  """Stands in for stories.loss.GromovWasserstein and keeps every solver output.

  Not a subclass: ott solvers are registered pytrees."""

  outputs: list = []

  def __init__(self, **kwargs):
    from ott.solvers.quadratic.gromov_wasserstein import GromovWasserstein

    self.kwargs = kwargs
    self.solver = GromovWasserstein(**kwargs)

  def __call__(self, problem):
    out = self.solver(problem)
    Recorder.outputs.append((self.kwargs, out))
    return out


def fgw_plan(x_pred, y, space_x, space_y, quadratic_weight=QUADRATIC_WEIGHT, epsilon=EPSILON):
  """Plan and diagnostics of the FGW problem of the STORIES loss, through the package's own function."""
  import jax.numpy as jnp
  import stories.loss

  n, m = len(x_pred), len(y)
  a, b = jnp.ones(n) / n, jnp.ones(m) / m
  original = stories.loss.GromovWasserstein
  stories.loss.GromovWasserstein = Recorder
  Recorder.outputs = []
  try:
    loss = stories.loss.quadratic_loss(jnp.asarray(x_pred, jnp.float32), a, jnp.asarray(y, jnp.float32), b,
                                       jnp.asarray(space_x, jnp.float32), jnp.asarray(space_y, jnp.float32),
                                       epsilon=epsilon, quadratic_weight=quadratic_weight, debias=False)
  finally:
    stories.loss.GromovWasserstein = original
  assert len(Recorder.outputs) == 1, "debias=False solves exactly one problem"
  kwargs, out = Recorder.outputs[0]
  T = np.asarray(out.matrix, dtype=np.float64)
  costs = np.asarray(out.costs)
  used = costs != -1
  info = {
    "solver_kwargs": kwargs,
    "loss_returned": float(loss),
    "reg_gw_cost": float(out.reg_gw_cost),
    "converged": bool(out.converged),
    "outer_iterations": int(used.sum()),
    "inner_all_converged": bool(np.asarray(out.linear_convergence)[used].all()),
    "costs": costs[used].tolist(),
    "finite": bool(np.isfinite(T).all()),
    "row_marginal_max_abs_err": float(np.abs(T.sum(axis=1) - 1 / n).max() * n),
    "col_marginal_max_abs_err": float(np.abs(T.sum(axis=0) - 1 / m).max() * m),
  }
  return T, info


def notebook_plan(x_pred, y, space_x, space_y, quadratic_weight=QUADRATIC_WEIGHT, epsilon=EPSILON):
  """The explicit call of the paper's matching notebook, for the same-code-path check."""
  import jax.numpy as jnp
  from ott.geometry.pointcloud import PointCloud
  from ott.problems.quadratic.quadratic_problem import QuadraticProblem
  from ott.solvers.quadratic.gromov_wasserstein import GromovWasserstein

  n, m = len(x_pred), len(y)
  geom_xx = PointCloud(jnp.asarray(space_x, jnp.float32), scale_cost=1 / np.sqrt(quadratic_weight))
  geom_yy = PointCloud(jnp.asarray(space_y, jnp.float32), scale_cost=1 / np.sqrt(quadratic_weight))
  geom_xy = PointCloud(jnp.asarray(x_pred, jnp.float32), jnp.asarray(y, jnp.float32), scale_cost=1 / (1 - quadratic_weight))
  problem = QuadraticProblem(geom_xx, geom_yy, geom_xy, a=jnp.ones(n) / n, b=jnp.ones(m) / m, fused_penalty=1.0)
  out = GromovWasserstein(threshold=1e-3, epsilon=epsilon, relative_epsilon=False)(problem)
  return np.asarray(out.matrix, dtype=np.float64)


def row_hill(T):
  """Effective number of targets of every row: exp(entropy) of the normalised row."""
  P = T / np.maximum(T.sum(axis=1, keepdims=True), 1e-300)
  with np.errstate(divide="ignore", invalid="ignore"):
    H = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
  return np.exp(H)


def top_k_kept(T, k=50):
  """Share of each row's mass in its k largest entries."""
  part = -np.partition(-T, k - 1, axis=1)[:, :k]
  return part.sum(axis=1) / np.maximum(T.sum(axis=1), 1e-300)


def self_test():
  """Toy sections: the matching must find a rotated, shifted, permuted copy, and the spatial term must help."""
  rng = np.random.default_rng(0)
  n = 300
  src_xy = rng.uniform(size=(n, 2))
  theta = 0.7
  rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
  perm = rng.permutation(n)
  tgt_xy = (src_xy @ rot.T + [3.0, -1.0])[perm]

  def standardise(xy):
    xy = xy - xy.mean(axis=0)
    return xy / xy.std(axis=0)

  def recovery(T):
    return float((T.argmax(axis=1) == np.argsort(perm)).mean())

  feats = rng.normal(scale=0.3, size=(n, 20))
  results = {}
  # A: informative expression, as in training
  T, info = fgw_plan(feats, (feats + rng.normal(scale=0.01, size=feats.shape))[perm], standardise(src_xy), standardise(tgt_xy))
  results["informative_expression"] = {"recovery": recovery(T), "converged": info["converged"]}
  # B: noisy expression; the spatial term must add to what expression alone recovers
  noisy = (feats + rng.normal(scale=0.6, size=feats.shape))[perm]
  T_fused, _ = fgw_plan(feats, noisy, standardise(src_xy), standardise(tgt_xy), quadratic_weight=0.5, epsilon=0.002)
  T_expr, _ = fgw_plan(feats, noisy, standardise(src_xy), standardise(tgt_xy), quadratic_weight=1e-9, epsilon=0.002)
  results["noisy_expression"] = {"recovery_fused_qw0.5": recovery(T_fused), "recovery_expression_only": recovery(T_expr)}
  ok_a = results["informative_expression"]["recovery"] >= 0.95
  ok_b = results["noisy_expression"]["recovery_fused_qw0.5"] >= results["noisy_expression"]["recovery_expression_only"] + 0.1
  results["status"] = "pass" if ok_a and ok_b else "fail"
  return results


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--trajectory_dir", default=str(cfg.TRAJECTORY_DIR))
  parser.add_argument("--input", default=str(cfg.INPUT))
  parser.add_argument("--outdir", default=str(cfg.OUT_DIR))
  parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
  parser.add_argument("--self_test", action="store_true", help="only run the toy self-test")
  parser.add_argument("--pairs", type=int, default=None, help="only the first N pairs (timing probe)")
  args = parser.parse_args()

  method = load_method("stories")  # python/methods/stories.py, unchanged
  method._setup_jax(args.device)
  import anndata as ad
  import jax
  import jax.numpy as jnp
  import orbax.checkpoint as ocp
  import scipy.sparse as sp
  from stories.potentials import MLPPotential
  from stories.steps.explicit import ExplicitStep

  outdir = Path(args.outdir).resolve()
  trajectory_dir = Path(args.trajectory_dir).resolve()
  if outdir == trajectory_dir or trajectory_dir in outdir.parents:
    raise SystemExit(f"refusing to write under {trajectory_dir}")
  start = time.perf_counter()
  report = {"backend": jax.default_backend(), "checks": {}, "status": "pass"}

  if args.self_test:
    result = self_test()
    print(json.dumps(result, indent=2))
    (outdir / "stories_fgw").mkdir(parents=True, exist_ok=True)
    (outdir / "stories_fgw" / "self_test.json").write_text(json.dumps(result, indent=2))
    sys.exit(0 if result["status"] == "pass" else 1)

  work = outdir / "stories_fgw"
  work.mkdir(parents=True, exist_ok=True)

  # ---- checkpoints: hash, copy, restore read-only from the copy --------------------------------
  potential = MLPPotential()
  template = potential.init(jax.random.PRNGKey(0), jnp.ones((1, 20)))
  params, hashes_before = {}, {}
  for model_name, (folder, step) in CHECKPOINTS.items():
    original = trajectory_dir / "stories" / folder
    hashes_before[model_name] = sha256_tree(original)
    copy = work / "checkpoint_copies" / folder
    if copy.exists():
      shutil.rmtree(copy)
    shutil.copytree(original, copy)
    manager = ocp.CheckpointManager(str(copy / "checkpoints"), options=ocp.CheckpointManagerOptions(read_only=True))
    steps = list(manager.all_steps())
    params[model_name] = manager.restore(step, args=ocp.args.StandardRestore(template))
    report["checks"][f"restore_{model_name}"] = {"steps_found": steps, "restored_step": step, "expected_step": step,
                                                 "status": "pass" if steps == [step] else "fail"}

  def potential_fun(model_name):
    return lambda u: potential.apply(params[model_name], u)

  stepper = ExplicitStep()

  def push(model_name, x, days, sub_steps):
    """Integrate dx/dt = -grad J over `days` days with `sub_steps` Euler steps per day (package code)."""
    x = jnp.asarray(x, jnp.float32)
    a = jnp.ones(len(x)) / len(x)
    return np.asarray(stepper.chained_inference_steps(x, a, potential_fun(model_name), float(days), int(round(days * sub_steps))),
                      dtype=np.float64)

  # ---- the input, in the wrapper's own spaces ---------------------------------------------------
  data = ad.read_zarr(args.input)
  times = data.obs["time"].to_numpy(dtype=float)
  obs_names = data.obs_names.astype(str).to_numpy()
  common, task_common = sys.modules["common"], sys.modules["task_common"]
  x_all, scale = task_common.shared_expression(data, 20, np.ones(data.n_obs, bool))
  x_all = np.asarray(x_all, dtype=np.float64)
  space = method._scale_space(data)  # per day: centred, each axis divided by its std
  days = np.unique(times)
  report["scale"] = float(scale)

  # ---- restore check against the saved outputs -------------------------------------------------
  saved = ad.read_zarr(trajectory_dir / "stories" / "celltransition.anndata.zarr")
  assert list(saved.obs_names.astype(str)) == list(obs_names)
  saved_params = json.loads(saved.uns["stories"])["params"]
  J = np.asarray(potential.apply(params["celltransition"], jnp.asarray(x_all, jnp.float32)), dtype=np.float64)
  velocity = -np.asarray(jax.vmap(jax.grad(potential_fun("celltransition")))(jnp.asarray(x_all, jnp.float32)), dtype=np.float64)
  before_last = times < days[-1]
  pred_saved = np.asarray(saved.obsm["stories_X_pred"], dtype=np.float64)
  pred_ours = np.full_like(pred_saved, np.nan)
  for t0 in days[:-1]:
    src = np.flatnonzero(np.isclose(times, t0))
    pred_ours[src] = push("celltransition", x_all[src], 1.0, 1)
  diffs = {
    "potential_max_abs_diff": float(np.abs(J - saved.obs["stories_potential"].to_numpy(dtype=float)).max()),
    "velocity_max_abs_diff": float(np.abs(velocity - np.asarray(saved.obsm["stories_velocity"], dtype=float)).max()),
    "x_pred_max_abs_diff": float(np.abs(pred_ours[before_last] - pred_saved[before_last]).max()),
    "x_pred_rel_rms_diff": float(np.sqrt(np.mean((pred_ours[before_last] - pred_saved[before_last]) ** 2))
                                 / np.sqrt(np.mean((pred_saved[before_last] - x_all[before_last]) ** 2))),
  }
  saved_gap = float(np.abs(pred_saved[before_last] - (x_all[before_last]
                                                      + np.asarray(saved.obsm["stories_velocity"], dtype=float)[before_last])).max())
  tol = {"pass": max(1e-5, 2 * saved_gap), "warn": RESTORE_WARN,
         "saved_internal_gap": saved_gap, "rule": "pass if <= 2 x the saved outputs' own X_pred vs X + velocity gap"}
  status = worst(*(graded(v, tol) for k, v in diffs.items() if k.endswith("max_abs_diff")))
  report["checks"]["reproduces_saved_celltransition"] = {**diffs, "tolerance": tol, "status": status}

  ex_saved = ad.read_zarr(trajectory_dir / "stories" / "extrapolation.anndata.zarr")
  ex_meta = json.loads(ex_saved.uns["meta"])
  ex_src = np.array([np.flatnonzero(obs_names == name)[0] for name in ex_saved.obs["source_obs"].astype(str)])
  ex_ours = push("extrapolation", x_all[ex_src], ex_meta["t_holdout"] - ex_meta["t_source"], 1)
  ex_diff = float(np.abs(ex_ours - np.asarray(ex_saved.obsm["X_pred"], dtype=float)).max())
  report["checks"]["reproduces_saved_extrapolation"] = {"x_pred_max_abs_diff": ex_diff, "scale_saved": ex_meta["scale"],
                                                        "tolerance": tol, "status": graded(ex_diff, tol)}

  # ---- settings audit: our run against the saved run parameters and the package -----------------
  import stories

  pkg = Path(stories.__file__).parent
  report["audit"] = {
    "package_version": getattr(stories, "__version__", "0.1.1 (dist-info)"),
    "package_sha256": {f: hashlib.sha256((pkg / f).read_bytes()).hexdigest() for f in ("loss.py", "spacetime.py", "steps/explicit.py")},
    "run_params": saved_params,
    "ours": {"quadratic_weight": QUADRATIC_WEIGHT, "epsilon": EPSILON, "gw_kwds": GW_KWDS, "fused_penalty": 1.0,
             "marginals": "uniform 1/1000 on both sides (balanced)", "debias": False, "step": "explicit (forward Euler)",
             "tau_days": 1.0, "sub_steps": VARIANTS, "expression": f"X_pca[:, :20] / {scale}",
             "space": "obsm['spatial'] per day, centred, each axis divided by its std (wrapper _scale_space)"},
    "matches_run": bool(saved_params["quadratic_weight"] == QUADRATIC_WEIGHT and saved_params["epsilon"] == EPSILON
                        and not saved_params["no_quadratic"] and saved_params["n_pcs"] == 20),
  }
  if not report["audit"]["matches_run"]:
    report["status"] = "fail"

  # ---- pushed states for direct predictions ----------------------------------------------------
  states = {}
  for variant, sub_steps in VARIANTS.items():
    for s in days[:-1]:
      src = np.flatnonzero(np.isclose(times, s))
      for t in days[days > s]:
        states[f"celltransition__{variant}__{s:g}__{t:g}"] = push("celltransition", x_all[src], t - s, sub_steps)
        if np.isclose(t, days[-1]):
          states[f"extrapolation__{variant}__{s:g}__{t:g}"] = push("extrapolation", x_all[src], t - s, sub_steps)
  np.savez_compressed(work / "stories_states.npz", obs_names=np.array(obs_names, dtype=str), times=times, x_shared=x_all, scale=scale, **states)

  # ---- FGW couplings ---------------------------------------------------------------------------
  pairs = list(zip(days[:-1], days[1:]))[: args.pairs]
  for variant, sub_steps in VARIANTS.items():
    name = "fgw" if variant == "euler1" else f"fgw_{variant}"
    blocks, arrays, per_pair = [], {}, {}
    hill = np.full(len(times), np.nan)
    for t0, t1 in pairs:
      src, tgt = np.flatnonzero(np.isclose(times, t0)), np.flatnonzero(np.isclose(times, t1))
      x_pred = states[f"celltransition__{variant}__{t0:g}__{t1:g}"]
      tic = time.perf_counter()
      T, info = fgw_plan(x_pred, x_all[tgt], space[src], space[tgt])
      info["seconds"] = round(time.perf_counter() - tic, 1)
      if variant == "euler1":
        T_nb = notebook_plan(x_pred, x_all[tgt], space[src], space[tgt])
        info["notebook_call_max_abs_diff"] = float(np.abs(T_nb - T).max() * len(src))
        info["same_code_path"] = bool(np.isclose(info["loss_returned"], info["reg_gw_cost"], rtol=1e-6)
                                      and info["notebook_call_max_abs_diff"] <= 1e-4)
      h = row_hill(T)
      hill[src] = h
      kept = top_k_kept(T, 50)
      info.update(rows_covered=int((T.sum(axis=1) > 0).sum()), rows=len(src),
                  hill_median=float(np.median(h)), hill_min=float(h.min()), hill_max=float(h.max()),
                  top50_kept_median=float(np.median(kept)), top50_kept_min=float(kept.min()))
      per_pair[f"{t0:g}->{t1:g}"] = info
      print(f"[{name}] {t0:g}->{t1:g}: converged={info['converged']} outer={info['outer_iterations']} "
            f"cost={info['reg_gw_cost']:.5f} hill_median={info['hill_median']:.1f} {info['seconds']}s", flush=True)
      blocks.append((src, tgt, T))
      arrays.update({f"T_{t0:g}_{t1:g}": T.astype(np.float32), f"xpred_{t0:g}_{t1:g}": x_pred,
                     f"y_{t0:g}_{t1:g}": x_all[tgt], f"space_x_{t0:g}_{t1:g}": space[src], f"space_y_{t0:g}_{t1:g}": space[tgt],
                     f"src_{t0:g}_{t1:g}": src, f"tgt_{t0:g}_{t1:g}": tgt})
    np.savez_compressed(work / f"{name}_plans.npz", **arrays)

    # the benchmark's coupling format: cells x cells, rows of day t over day t+1, scaled so a row sums to about 1
    rows, cols, vals = [], [], []
    t_next = np.full(len(times), np.nan)
    for src, tgt, T in blocks:
      r, c = np.nonzero(T)
      rows.append(src[r])
      cols.append(tgt[c])
      vals.append(T[r, c] * len(src))
      t_next[src] = times[tgt[0]]
    coupling = sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(times), len(times)))
    out = ad.AnnData(obs={"t_next": t_next, "row_mass": np.asarray(coupling.sum(axis=1)).ravel(), "fgw_hill": hill},
                     obsp={"coupling": coupling})
    out.obs_names = obs_names
    out.uns["stories"] = json.dumps({"params": {**saved_params, "coupling": name, "sub_steps_per_day": sub_steps,
                                                "gw_kwds": GW_KWDS, "marginals": "uniform", "debias": False},
                                     "pairs": per_pair, "jax_backend": jax.default_backend()}, default=str)
    zarr_dir = outdir / f"stories_{name}"
    zarr_dir.mkdir(parents=True, exist_ok=True)
    out.write_zarr(zarr_dir / "celltransition.anndata.zarr")
    report[name] = per_pair
    covered = all(p["rows_covered"] == p["rows"] for p in per_pair.values())
    finite = all(p["finite"] for p in per_pair.values())
    converged = all(p["converged"] and p["inner_all_converged"] for p in per_pair.values())
    same = all(p.get("same_code_path", True) for p in per_pair.values())
    status = "fail" if not (covered and finite and same) else "pass" if converged else "warn"
    report["checks"][f"{name}_coupling"] = {"all_rows_covered": covered, "finite": finite, "all_converged": converged,
                                            "same_code_path": same, "status": status}

  # ---- the originals were never touched -------------------------------------------------------
  for model_name, (folder, _) in CHECKPOINTS.items():
    after = sha256_tree(trajectory_dir / "stories" / folder)
    report["checks"][f"checkpoint_unchanged_{model_name}"] = {"status": "pass" if after == hashes_before[model_name] else "fail",
                                                              "files": len(after)}
  report["status"] = worst(report["status"], *(c["status"] for c in report["checks"].values()))
  report["seconds"] = round(time.perf_counter() - start, 1)
  report["python"] = platform.python_version()
  (work / "stories_fgw_report.json").write_text(json.dumps(report, indent=2, default=str))
  print(json.dumps({"status": report["status"], "checks": {k: v["status"] for k, v in report["checks"].items()},
                    "seconds": report["seconds"]}, indent=2))
  sys.exit({"pass": 0, "warn": 2, "fail": 1}[report["status"]])


if __name__ == "__main__":
  main()
