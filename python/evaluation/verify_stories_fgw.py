"""Independent checks of the STORIES FGW plans written by stories_fgw_coupling.py (benchmark env, CPU).

  objective   float64 recomputation of the cost ott-jax reported, from the saved plan and inputs
  pot         POT's entropic FGW, an independent implementation, with ott's convention mapped
              (fgw_reference.pot_parameters), on the first and the last pair: total variation to ott's plan
  ordering    the objective ott's iterations minimise is lower at its plan than at the product plan and at
              v1's expression-only adapter plan

    uv run --frozen --no-sync python python/evaluation/verify_stories_fgw.py

Writes stories_fgw/verification_report.json. Exit code 0 pass, 2 warn, 1 fail.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import ot

import eval_config as cfg
from fgw_reference import objective_terms, pot_parameters, scaled_costs

QUADRATIC_WEIGHT, EPSILON = 1e-3, 0.01
TOL = {"objective_rel": (1e-3, 1e-2), "pot_tv": (0.05, 0.15)}  # (pass, warn)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--fgw_dir", default=str(cfg.STORIES_FGW_DIR))
parser.add_argument("--v1_adapter", default=str(cfg.REPO / "output" / "python" / "evaluation_v1" / "adapter" / "stories_blocks.npz"))
parser.add_argument("--pot_pairs", default="first,last")
args = parser.parse_args()

start = time.perf_counter()
fgw_dir = Path(args.fgw_dir)
plans = np.load(fgw_dir / "fgw_plans.npz")
report = json.loads((fgw_dir / "stories_fgw_report.json").read_text())
adapter = np.load(args.v1_adapter) if Path(args.v1_adapter).exists() else None
pairs = sorted({k[2:] for k in plans.files if k.startswith("T_")}, key=lambda p: float(p.split("_")[0]))
pot_pairs = {"first": pairs[0], "last": pairs[-1]}
pot_selected = [pot_pairs[p] for p in args.pot_pairs.split(",") if p]


def grade(value, tol):
  return "pass" if value <= tol[0] else "warn" if value <= tol[1] else "fail"


out = {"pairs": {}, "tolerances": TOL}
statuses = []
for pair in pairs:
  T = plans[f"T_{pair}"].astype(np.float64)
  M, C1, C2 = scaled_costs(plans[f"xpred_{pair}"], plans[f"y_{pair}"], plans[f"space_x_{pair}"], plans[f"space_y_{pair}"],
                           QUADRATIC_WEIGHT)
  terms = objective_terms(T, M, C1, C2, EPSILON)
  reported = report["fgw"][pair.replace("_", "->")]["reg_gw_cost"]
  rel = abs(terms["reported"] - reported) / abs(reported)
  entry = {"ott_reg_gw_cost": reported, "float64_terms": terms, "objective_rel_diff": rel,
           "objective_status": grade(rel, TOL["objective_rel"])}
  statuses.append(entry["objective_status"])

  # ordering: the minimised objective at the plan vs at other feasible plans
  n, m = T.shape
  product = np.full((n, m), 1.0 / (n * m))
  others = {"product": objective_terms(product, M, C1, C2, EPSILON)["stationary"]}
  if adapter is not None and f"T_{pair.split('_')[0]}_{pair.split('_')[1]}" in adapter.files:
    others["v1_expression_only_adapter"] = objective_terms(adapter[f"T_{pair}"].astype(np.float64), M, C1, C2, EPSILON)["stationary"]
  entry["ordering"] = {"ott_plan": terms["stationary"], **others,
                       "ott_lowest": bool(all(terms["stationary"] <= v for v in others.values()))}
  statuses.append("pass" if entry["ordering"]["ott_lowest"] else "fail")

  if pair in pot_selected:
    tic = time.perf_counter()
    raw_M = M / (1 - QUADRATIC_WEIGHT)
    raw_C1, raw_C2 = C1 / np.sqrt(QUADRATIC_WEIGHT), C2 / np.sqrt(QUADRATIC_WEIGHT)
    params = pot_parameters(QUADRATIC_WEIGHT, EPSILON)
    a, b = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    T_pot, log = ot.gromov.entropic_fused_gromov_wasserstein(
      raw_M, raw_C1, raw_C2, a, b, loss_fun="square_loss", epsilon=params["epsilon"], alpha=params["alpha"],
      max_iter=200, tol=1e-7, log=True, numItermax=20_000, stopThr=1e-9)
    tv = 0.5 * float(np.abs(T_pot - T).sum())
    entry["pot"] = {"params": params, "total_variation": tv, "seconds": round(time.perf_counter() - tic, 1),
                    "status": grade(tv, TOL["pot_tv"]),
                    "objective_at_pot_plan": objective_terms(T_pot, M, C1, C2, EPSILON)["stationary"]}
    statuses.append(entry["pot"]["status"])
  out["pairs"][pair] = entry
  print(pair, json.dumps({"objective_rel_diff": round(rel, 6), "ott_lowest": entry["ordering"]["ott_lowest"],
                          "pot_tv": entry.get("pot", {}).get("total_variation")}), flush=True)

order = {"pass": 0, "warn": 1, "fail": 2}
out["status"] = max(statuses, key=order.get)
out["seconds"] = round(time.perf_counter() - start, 1)
(fgw_dir / "verification_report.json").write_text(json.dumps(out, indent=2))
print(json.dumps({"status": out["status"], "seconds": out["seconds"]}))
sys.exit({"pass": 0, "warn": 2, "fail": 1}[out["status"]])
