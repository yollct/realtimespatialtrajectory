"""Run one task of one trajectory method, in the environment of that method.

    <env>/bin/python python/run_task.py --method socs --task celltransition \\
        --input output/python/trajectory/input.anndata.zarr \\
        --output output/python/trajectory/socs/celltransition.anndata.zarr \\
        --param socs_repo=tools/SOCS --param max_iters=200

The method is python/methods/<method>.py or python/control_methods/<method>.py, a module with
one function per task (see python/methods/common.py). --param key=value is passed to that
function; values are parsed as JSON when they can be (200, 0.5, true), else kept as text.

Outputs:
  celltransition  obsp["coupling"] (cells x cells, rows sum to 1), obs["t_next"]
  extrapolation   one row per predicted cell: obsm["X_pred"], obsm["xy_pred"] (if the method
                  predicts positions), obs["weight"], obs["source_obs"]; uns["meta"]
Both carry uns["benchmark"]: wall time per phase and peak memory, as JSON.
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

python_dir = Path(__file__).resolve().parent
# a method module may be named like the package it wraps (stories.py imports `stories`), so
# neither the methods folder nor this folder may come first on sys.path
sys.path = [p for p in sys.path if Path(p or ".").resolve() != python_dir]


def load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


# the methods import these by their plain names
common = load("common", python_dir / "methods" / "common.py")
task_common = load("task_common", python_dir / "methods" / "task_common.py")

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
  # under a main guard: CellRank (in STORIES) starts worker processes with spawn on macOS,
  # which re-imports this script
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--method", required=True)
  parser.add_argument("--method_id", default=None, help="Name of the result (default: --method), to run one module twice.")
  parser.add_argument("--task", required=True, choices=["celltransition", "extrapolation"])
  parser.add_argument("--input", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--outdir", default=None, help="For checkpoints and models. Default: next to --output.")
  parser.add_argument("--t_holdout", type=float, default=None, help="Extrapolation: the held-out (last) time.")
  parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
  args = parser.parse_args()

  path = next(
    (p for p in [python_dir / "methods" / f"{args.method}.py", python_dir / "control_methods" / f"{args.method}.py"] if p.exists()),
    None,
  )
  if path is None:
    sys.exit(f"No python/methods/{args.method}.py or python/control_methods/{args.method}.py")
  module = load(f"method_{args.method}", path)
  if args.task not in module.SUPPORTED:
    sys.exit(f"{args.method} supports {module.SUPPORTED}, not {args.task}")

  params = {}
  for item in args.param:
    key, _, value = item.partition("=")
    try:
      params[key] = json.loads(value)
    except json.JSONDecodeError:
      params[key] = value

  function = getattr(module, args.task)
  signature = inspect.signature(function).parameters
  outdir = args.outdir or str(Path(args.output).parent)
  os.makedirs(outdir, exist_ok=True)
  if "outdir" in signature:
    params["outdir"] = outdir
  if "threads" in signature and "threads" not in params:
    params["threads"] = os.cpu_count()  # os.sched_getaffinity does not exist on macOS
  if args.task == "extrapolation":
    if args.t_holdout is None:
      sys.exit("--t_holdout is required for extrapolation")
    params["t_holdout"] = args.t_holdout

  print(f"Reading {args.input}", flush=True)
  adata = ad.read_zarr(args.input)
  bm = common.Bench()
  print(f"Running {args.method}.{args.task}({', '.join(f'{k}={v!r}' for k, v in params.items())})", flush=True)
  result = function(adata, bm, **params)

  if args.task == "celltransition":
    out, coupling, t_next = result
    out = common.finish_output(out, coupling, t_next)
  else:
    prediction, meta = result
    x_pred = np.asarray(prediction["X_pred"], dtype=np.float64)
    n = len(x_pred)
    weights = np.asarray(prediction.get("weights", np.full(n, 1.0 / n)), dtype=np.float64)
    out = common.make_output(adata[:0], args.method_id or args.method)
    out = ad.AnnData(
      obs=pd.DataFrame(
        {
          "weight": weights / weights.sum(),
          "source_obs": np.asarray(prediction.get("source_obs", np.full(n, "")), dtype=str).astype(object),
        },
        index=pd.Index([f"pred_{i}" for i in range(n)], dtype=object),
      ),
      obsm={"X_pred": x_pred},
      uns=dict(out.uns),
    )
    if prediction.get("xy_pred") is not None:
      out.obsm["xy_pred"] = np.asarray(prediction["xy_pred"], dtype=np.float64)
    out.uns["meta"] = meta

  out.uns["method_id"] = args.method_id or args.method
  out.uns["task_id"] = args.task
  out.uns["benchmark"] = bm.summary()
  common.jsonable_uns(out)
  print(f"Writing {args.output}: {out.shape}; benchmark {out.uns['benchmark']}", flush=True)
  out.write_zarr(args.output)


if __name__ == "__main__":
  main()
