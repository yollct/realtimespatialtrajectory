"""Recompute stVCR's predicted states for the celltransition task, from its saved model. No training.

stVCR's celltransition run saved its coupling, its trained model and its rigid transformation, but
not the state it pushed each cell to. This script rebuilds those states:

  1. It runs the wrapper python/methods/stvcr.py unchanged (shared expression space, stVCR's
     pp_init, the ODE push, the exact-OT matching), with the parameters saved in the output.
  2. stVCR's train_stvcr is replaced by a stand-in that trains nothing: it applies the saved
     rigid transformation to the positions, as train_stvcr does once training ends
     (tools/stVCR/src/stvcr/training/train.py:102-108). The wrapper then loads the saved model.
  3. It records what the wrapper's _push returns: the pushed states and log growth weights.

The whole pipeline runs twice, to check it is deterministic, and the recomputed coupling is
compared with the saved one (checks V1-V4, see README.md). Nothing is written into the run
directory. Run in the stvcr environment, on CPU:

    CUDA_VISIBLE_DEVICES= tools/envs/stvcr/bin/python python/evaluation/recompute_stvcr_states.py

Exit code 0 = pass, 2 = warn, 1 = fail.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import eval_config as cfg
from couplings import compare_couplings
from method_helpers import load_common, load_method

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default=str(cfg.INPUT))
parser.add_argument("--run_dir", default=str(cfg.TRAJECTORY_DIR / "stvcr"))
parser.add_argument("--stvcr_repo", default=str(cfg.REPO / "tools" / "stVCR"))
parser.add_argument("--outdir", default=str(cfg.STVCR_STATES_DIR))
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import anndata as ad  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(args.threads)
common, task_common = load_common()
stvcr = load_method("stvcr")
run_dir, outdir = Path(args.run_dir), Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
start = time.perf_counter()


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_training(adata, model_path, rigid_transformation_path, config=None, use_growth=True, use_alignment=True,
                device=None, **kw):
  """Stand-in for stVCR's train_stvcr: no training, only its last step (train.py:102-108) with the
  saved rigid transformation. The wrapper then loads the saved model from model_path."""
  for path in (model_path, rigid_transformation_path):
    if not os.path.isfile(path):
      raise FileNotFoundError(f"{path}: the saved stVCR model is needed, and training is not allowed here")
  rigid = torch.load(rigid_transformation_path, map_location="cpu", weights_only=False)
  integral_time = list(np.unique(adata.obs["time_input"]))
  adata.obsm["X_spatial_aligned"] = np.zeros_like(adata.obsm["X_spatial_input"])
  with torch.no_grad():
    for i, t in enumerate(integral_time):
      sel = (adata.obs["time_input"] == t).to_numpy()
      spatial_i = torch.tensor(adata[sel, :].obsm["X_spatial_input"].copy(), dtype=torch.float32)
      if i > 0:
        spatial_i = rigid(spatial_i, i)
      adata.obsm["X_spatial_aligned"][sel, :] = spatial_i.detach().cpu().numpy()


# make the stand-in the train_stvcr that the wrapper imports
stvcr._import_stvcr(args.stvcr_repo)
sys.modules["stvcr.training.train"].train_stvcr = no_training

# record what _train and _push return, calling the wrapper's own functions
captured = {"train": None, "push": []}
original_train, original_push = stvcr._train, stvcr._push


def recording_train(*a, **kw):
  result = original_train(*a, **kw)
  captured["train"] = result
  return result


def recording_push(model, z0, t_from, t_to, batch):
  z_end, logw = original_push(model, z0, t_from, t_to, batch)
  captured["push"].append((t_from, t_to, z_end, logw))
  return z_end, logw


stvcr._train, stvcr._push = recording_train, recording_push

adata = ad.read_zarr(args.input)
saved = ad.read_zarr(run_dir / "celltransition.anndata.zarr")
saved_stvcr = json.loads(saved.uns["stvcr"])
params = saved_stvcr["params"]
times = adata.obs["time"].to_numpy(dtype=float)
checks = {"V0_same_cells_same_order": list(saved.obs_names) == list(adata.obs_names.astype(str))}


def run_once():
  captured["train"], captured["push"] = None, []
  kw = {key: params[key] for key in stvcr.DEFAULTS}
  out, coupling, _ = stvcr.celltransition(
    adata, common.Bench(), outdir=str(run_dir), device="cpu", stvcr_repo=args.stvcr_repo,
    coupling_k=params["coupling_k"], expression_weight=params["expression_weight"], **kw,
  )
  train, _, spatial_scale, t_origin = captured["train"]
  sd = train.obsm["X_spatial_aligned"].shape[1]
  n, n_pcs = adata.n_obs, train.obsm["X_gene_input"].shape[1]
  x_pred, xy_pred, logw = np.full((n, n_pcs), np.nan), np.full((n, sd), np.nan), np.full(n, np.nan)
  for (t0, _t1), (_, _, z_end, lw) in zip(common.consecutive_pairs(adata), captured["push"]):
    src = common.cells_at(adata, t0)
    x_pred[src], xy_pred[src], logw[src] = z_end[:, sd:], z_end[:, :sd], lw
  states = {
    "x_pred_shared": x_pred, "xy_pred_aligned": xy_pred, "logw": logw, "growth": np.exp(logw),
    "x_spatial_aligned": np.asarray(train.obsm["X_spatial_aligned"], dtype=np.float64),
    "x_gene_input": np.asarray(train.obsm["X_gene_input"], dtype=np.float64),
  }
  return out, sp.csr_matrix(coupling), states, float(spatial_scale), float(t_origin)


out, coupling, states, spatial_scale, t_origin = run_once()
out2, coupling2, states2, _, _ = run_once()
recomputed = out.uns["stvcr"]

rel = lambda a, b: abs(a - b) / abs(b)  # noqa: E731
checks["V1_shared_scale"] = rel(recomputed["scale"], saved_stvcr["scale"]) <= 1e-6 and rel(recomputed["scale"], cfg.STORED_SHARED_SCALE) <= 1e-6
checks["V2a_deterministic"] = (abs(coupling - coupling2).max() == 0) and all(
  np.array_equal(states[k], states2[k], equal_nan=True) for k in states
)
checks["V2b_spatial_scale"] = rel(spatial_scale, saved_stvcr["spatial_scale"]) <= 1e-6
growth_saved = saved.obs["stvcr_growth"].to_numpy(dtype=float)
has = np.isfinite(growth_saved)
growth_diff = float(np.abs(states["growth"][has] - growth_saved[has]).max())
mean_growth_diff = max(
  abs(recomputed["pairs"][key]["mean_growth"] - saved_stvcr["pairs"][key]["mean_growth"]) for key in saved_stvcr["pairs"]
)
checks["V3_growth"] = growth_diff <= 1e-5 and mean_growth_diff <= 1e-6
comparison = compare_couplings(saved.obsp["coupling"], coupling, times)
v4_strict = all(
  c["nnz_saved"] == c["nnz_recomputed"] and c["rows_identical_support"] == 1.0 and c["max_abs_diff"] <= 1e-5
  for c in comparison.values()
)
checks["V4_coupling_reproduced"] = v4_strict
min_support = min(c["rows_identical_support"] for c in comparison.values())

if all(checks.values()):
  status = "pass"
elif all(v for k, v in checks.items() if not k.startswith("V4")) and min_support >= 0.995:
  status = "warn"
else:
  status = "fail"

np.savez(
  outdir / "stvcr_states.npz",
  obs_names=np.array(adata.obs_names.astype(str), dtype=str), time=times,
  scale=recomputed["scale"], spatial_scale=spatial_scale, t_origin=t_origin, **states,
)
sp.save_npz(outdir / "recomputed_coupling.npz", coupling)
report = {
  "status": status,
  "checks": {k: bool(v) for k, v in checks.items()},
  "details": {
    "scale": {"recomputed": recomputed["scale"], "saved": saved_stvcr["scale"]},
    "spatial_scale": {"recomputed": spatial_scale, "saved": saved_stvcr["spatial_scale"]},
    "growth_max_abs_diff": growth_diff,
    "mean_growth_max_abs_diff": mean_growth_diff,
    "coupling_per_pair": comparison,
    "min_rows_identical_support": min_support,
    "t_origin": t_origin,
  },
  "params_used": {k: params[k] for k in stvcr.DEFAULTS} | {"coupling_k": params["coupling_k"], "expression_weight": params["expression_weight"], "device": "cpu"},
  "files": {
    "model": {"path": str(run_dir / "stvcr_celltransition_model.pt"), "sha256": sha256(run_dir / "stvcr_celltransition_model.pt")},
    "rigid": {"path": str(run_dir / "stvcr_celltransition_rigid.pt"), "sha256": sha256(run_dir / "stvcr_celltransition_rigid.pt")},
  },
  "training": "none: train_stvcr replaced by a stand-in that applies the saved rigid transformation",
  "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "anndata": ad.__version__},
  "command": sys.argv,
  "seconds": round(time.perf_counter() - start, 1),
}
(outdir / "stvcr_states_report.json").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps({"status": status, "checks": report["checks"], "min_rows_identical_support": min_support,
                  "growth_max_abs_diff": growth_diff}, indent=2))
sys.exit({"pass": 0, "warn": 2, "fail": 1}[status])
