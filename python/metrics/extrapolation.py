"""Compare the predicted cells of the held-out last timepoint with the observed ones. Lower is better.

The prediction and the observed cells are point clouds: the cells need not correspond one to
one, and predicted cells may carry weights (stVCR's growth). Expression is compared in the
space the methods were given (the first n_pcs PCs divided by `scale`, both from uns["meta"]).
Methods may predict positions in their own frame, so the observed section is first rotated
onto the predicted one: optimal transport matches the cells, a Procrustes fit gives the
rotation, repeated a few times. Space and expression are scaled by the spread of the observed
cells, so that both count equally. Methods without positions (STORIES) get NaN on those.

Metrics:
  w_expression   Wasserstein-2 distance between the expression
  w_spatial      Wasserstein-2 distance between the positions
  w_joint        Wasserstein-2 distance between position and expression together
  composition    total variation distance between the shares of the tissues; each predicted
                 cell, and every observed held-out cell, gets the majority tissue of its 5
                 nearest observed cells (in expression) at the timepoint before
"""

import argparse
import json

import anndata as ad
import numpy as np
import ot
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", required=True, help="The input of the methods, held-out cells included.")
parser.add_argument("--input_prediction", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--max_cells", type=int, default=3000, help="Cells sampled from each side for the OT, which is dense.")
parser.add_argument("--n_align_iter", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

data = ad.read_zarr(args.input)
pred = ad.read_zarr(args.input_prediction)
meta = json.loads(pred.uns["meta"])
t_holdout, n_pcs, scale = float(meta["t_holdout"]), int(meta["n_pcs"]), float(meta["scale"])
time = data.obs["time"].to_numpy(dtype=float)
x_all = np.asarray(data.obsm["X_pca"][:, :n_pcs], dtype=np.float64) / scale
held = np.flatnonzero(np.isclose(time, t_holdout))
rng = np.random.default_rng(args.seed)


def sample(n):
  return np.sort(rng.choice(n, size=min(n, args.max_cells), replace=False))


sol_idx, pred_idx = held[sample(len(held))], sample(pred.n_obs)
sol_exp = x_all[sol_idx]
pred_exp = np.asarray(pred.obsm["X_pred"], dtype=np.float64)[pred_idx]
a = pred.obs["weight"].to_numpy(dtype=float)[pred_idx]
a = a / a.sum()
b = np.full(len(sol_idx), 1 / len(sol_idx))
exp_scale = np.sqrt(((sol_exp - sol_exp.mean(axis=0)) ** 2).sum(axis=1).mean())
sol_exp, pred_exp = sol_exp / exp_scale, pred_exp / exp_scale


def plan(cost):
  return ot.emd(a, b, cost, numItermax=10_000_000)


def w2(cost):
  return float(np.sqrt(max(ot.emd2(a, b, cost, numItermax=10_000_000), 0.0)))


m_exp = ot.dist(pred_exp, sol_exp)
metrics = {"w_expression": w2(m_exp), "w_spatial": float("nan"), "w_joint": float("nan")}

if "xy_pred" in pred.obsm:
  sol_spa = np.asarray(data.obsm["spatial"], dtype=np.float64)[sol_idx]
  pred_spa = np.asarray(pred.obsm["xy_pred"], dtype=np.float64)[pred_idx]
  sol_spa = sol_spa - sol_spa.mean(axis=0)
  pred_spa = pred_spa - a @ pred_spa
  spa_scale = np.sqrt((sol_spa**2).sum(axis=1).mean())
  sol_spa, pred_spa = sol_spa / spa_scale, pred_spa / spa_scale
  # match on expression first, then on expression and position together
  pi = plan(m_exp)
  for _ in range(args.n_align_iter):
    h = sol_spa.T @ pi.T @ pred_spa
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    sol_spa = sol_spa @ (u @ np.diag([1] * (h.shape[0] - 1) + [d]) @ vt)
    pi = plan(m_exp + ot.dist(pred_spa, sol_spa))
  m_spa = ot.dist(pred_spa, sol_spa)
  metrics["w_spatial"] = w2(m_spa)
  metrics["w_joint"] = w2(m_spa + m_exp)

# composition: label every cell by its nearest observed cells at the neighbouring timepoints
ref = np.flatnonzero(np.isin(time, [t for t in [meta.get("t_source"), meta.get("t_next")] if t is not None]))
labels = data.obs["label"].astype(str).to_numpy()
codes, inverse = np.unique(labels, return_inverse=True)
tree = cKDTree(x_all[ref])


def transfer(x, k=5):
  _, nn = tree.query(x, k=k)
  votes = inverse[ref][np.asarray(nn).reshape(len(x), k)]
  return np.array([np.bincount(v, minlength=len(codes)).argmax() for v in votes])


share_sol = np.bincount(transfer(x_all[held]), minlength=len(codes)) / len(held)
w_all = pred.obs["weight"].to_numpy(dtype=float)
share_pred = np.bincount(transfer(np.asarray(pred.obsm["X_pred"])), weights=w_all, minlength=len(codes)) / w_all.sum()
metrics["composition"] = float(0.5 * np.abs(share_sol - share_pred).sum())

print(metrics, flush=True)
with open(args.output, "w") as f:
  json.dump(
    {
      "dataset_id": pred.uns["dataset_id"],
      "normalization_id": pred.uns["normalization_id"],
      "method_id": pred.uns["method_id"],
      "task_id": "extrapolation",
      "metric_ids": list(metrics),
      "metric_values": list(metrics.values()),
    },
    f,
    indent=2,
  )
