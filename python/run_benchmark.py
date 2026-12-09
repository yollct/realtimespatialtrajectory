"""Run the whole benchmark on one dataset: split, methods, controls and metrics.

The dataset is the Stereo-seq mouse embryo atlas (E9.5 to E16.5). Three tasks:

  label_projection  the cells of one timepoint are held out, and methods predict their tissue
                    from the other timepoints
  celltransition    every tool maps each cell onto its descendants at the next timepoint
                    (a cells x cells transition matrix)
  extrapolation     every tool is trained without the last timepoint (E16.5) and predicts its
                    cells (expression and, if it can, positions)

Each trajectory tool (SOCS, STORIES, stVCR, and moscot as a baseline) runs every task its module lists in SUPPORTED, in
its own environment (tools/envs/<tool>), through python/run_task.py. A tool whose environment
is missing is skipped, and a tool that fails is reported but does not stop the others.

Every step is a separate script that reads and writes files, so that each one can be run
(and debugged) on its own. Run from the root of the repository, after fetching the dataset:

    uv run scripts/fetch_dataset.py
    uv run python/run_benchmark.py           # full settings
    uv run python/run_benchmark.py --quick   # few cells and iterations, to test the wiring
"""

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="Few cells and iterations: checks that everything runs.")
parser.add_argument("--tools", nargs="*", default=None, help="Only these trajectory tools (default: all).")
parser.add_argument("--tasks", nargs="*", default=["celltransition", "extrapolation"])
cli = parser.parse_args()

dataset = "data/stereoseq_mouseembryo_anndata.zarr"
# the full dataset has 520,815 cells: develop on a stratified subsample
cells_per_timepoint = 100 if cli.quick else 1000
test_timepoint = "E12.5"  # label projection
extrapolation_timepoint = "E16.5"  # the last timepoint: trained without, then predicted
t_holdout = float(extrapolation_timepoint.lstrip("E"))
out = Path("output/python_quick" if cli.quick else "output/python")
out.mkdir(parents=True, exist_ok=True)
traj = out / "trajectory"
traj.mkdir(exist_ok=True)

# the template sets this on the docker image of every component: anndata then writes
# zarr v3 stores with sharded arrays, i.e. fewer, larger files
env = os.environ | {"ANNDATA_AUTO_SHARD_ZARR_V3": "1"}

# trajectory tools: the python of their environment and their parameters
envs = Path("tools/envs")
tools = {
  "socs": {"python": envs / "socs/bin/python", "params": {"socs_repo": "tools/SOCS", "max_iters": 1000}},
  "stories": {"python": envs / "stories/bin/python", "params": {"max_iter": 10_000}},
  "stvcr": {"python": envs / "stvcr/bin/python", "params": {"stvcr_repo": "tools/stVCR", "n_epochs": 2000}},
  # baseline: optimal transport (fused Gromov-Wasserstein with the positions), as moscot ships it
  "moscot": {"python": envs / "moscot/bin/python", "params": {}},
}
if cli.quick:
  tools["socs"]["params"]["max_iters"] = 20
  tools["stories"]["params"].update(max_iter=5, patience=5)  # about 20 s per step on a laptop CPU
  tools["stvcr"]["params"]["n_epochs"] = 20
# controls run in this environment
# random_transition: negative control for celltransition
# true_cells: positive control for extrapolation (it reads the held-out cells)
controls = ["random_transition", "true_cells"]


def run(script, python=sys.executable, check=True, **arguments):
  """Run one step of the benchmark, as `python python/<script> --name value ...`.

  A list value repeats the flag. Returns whether it succeeded."""
  cmd = [f"python/{script}"]
  for name, value in arguments.items():
    for v in value if isinstance(value, list) else [value]:
      cmd += [f"--{name}", str(v)]
  print(f"\n>> {python} {' '.join(cmd)}", flush=True)
  result = subprocess.run([str(python), *cmd], env=env)
  if check and result.returncode:
    sys.exit(f"{script} failed")
  return result.returncode == 0


def supported(method_id):
  """The tasks a method module lists in SUPPORTED, read without importing it."""
  for folder in ["methods", "control_methods"]:
    path = Path(f"python/{folder}/{method_id}.py")
    if path.exists():
      for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SUPPORTED" for t in node.targets):
          return tuple(ast.literal_eval(node.value))
  return ()


def long_table(score_files):
  rows = []
  for score_file in score_files:
    score = json.loads(score_file.read_text())
    for metric_id, metric_value in zip(score["metric_ids"], score["metric_values"]):
      rows.append({
        "task_id": score.get("task_id", "label_projection"),
        "dataset_id": score["dataset_id"],
        "normalization_id": score["normalization_id"],
        "method_id": score["method_id"],
        "metric_id": metric_id,
        "metric_value": metric_value,
      })
  return pd.DataFrame(rows)


# ---- data ----------------------------------------------------------------------------------

run(
  "data_processors/process_stereoseq_mouseembryo.py",
  input=dataset,
  cells_per_timepoint=cells_per_timepoint,
  test_timepoint=test_timepoint,
  output_train=out / "train.anndata.zarr",
  output_test=out / "test.anndata.zarr",
  output_solution=out / "solution.anndata.zarr",
  # all kept cells, numeric time and tissue label: the input of the trajectory tools
  output_input=traj / "input.anndata.zarr",
)

# ---- label projection ----------------------------------------------------------------------

methods = ["logistic_regression"]
control_methods = ["true_labels", "random_labels"]
metrics = ["accuracy"]

score_files = []
for method_id in control_methods + methods:
  (out / method_id).mkdir(exist_ok=True)
  prediction = out / method_id / "prediction.anndata.zarr"

  # only control methods get to see the solution
  if method_id in control_methods:
    run(
      f"control_methods/{method_id}.py",
      input_train=out / "train.anndata.zarr",
      input_test=out / "test.anndata.zarr",
      input_solution=out / "solution.anndata.zarr",
      output=prediction,
    )
  else:
    run(
      f"methods/{method_id}.py",
      input_train=out / "train.anndata.zarr",
      input_test=out / "test.anndata.zarr",
      output=prediction,
    )

  for metric in metrics:
    score_file = out / method_id / f"{metric}.score.json"
    run(
      f"metrics/{metric}.py",
      input_solution=out / "solution.anndata.zarr",
      input_prediction=prediction,
      output=score_file,
    )
    score_files.append(score_file)

scores = long_table(score_files)
scores.to_csv(out / "scores.csv", index=False)
print(f"\n{scores.to_string(index=False)}")

# sanity check: the controls should bracket the method
accuracy = scores[scores["metric_id"] == "accuracy"].set_index("method_id")["metric_value"]
if accuracy["true_labels"] != 1:
  sys.exit(f"true_labels should score 1, got {accuracy['true_labels']}")
if not accuracy["random_labels"] < accuracy["logistic_regression"] <= accuracy["true_labels"]:
  sys.exit("Expected random_labels < logistic_regression <= true_labels")
print("\nThe controls bracket the method.")

# ---- celltransition and extrapolation ------------------------------------------------------

runs = [(c, sys.executable, {}) for c in controls]
for tool, spec in tools.items():
  if cli.tools is not None and tool not in cli.tools:
    continue
  if not spec["python"].exists():
    print(f"\n{spec['python']} not found: skipping {tool}, see the README to set it up", flush=True)
    continue
  runs.append((tool, spec["python"], spec["params"]))

traj_scores, status = [], []
for method_id, python, params in runs:
  for task in [t for t in cli.tasks if t in supported(method_id)]:
    method_dir = traj / method_id
    method_dir.mkdir(parents=True, exist_ok=True)
    prediction = method_dir / f"{task}.anndata.zarr"
    extra = {"t_holdout": t_holdout} if task == "extrapolation" else {}
    ok = run(
      "run_task.py",
      python=python,
      check=False,
      method=method_id,
      task=task,
      input=traj / "input.anndata.zarr",
      output=prediction,
      outdir=method_dir,
      param=[f"{k}={v}" for k, v in params.items()],
      **extra,
    )
    if ok:
      score_file = method_dir / f"{task}.score.json"
      ok = run(
        f"metrics/{task}.py",
        check=False,
        input=traj / "input.anndata.zarr",
        input_prediction=prediction,
        output=score_file,
      )
      if ok:
        traj_scores.append(score_file)
    status.append({"method_id": method_id, "task_id": task, "status": "ok" if ok else "FAILED"})

status = pd.DataFrame(status)
print(f"\n{status.to_string(index=False)}")
if traj_scores:
  scores = long_table(traj_scores)
  scores.to_csv(traj / "scores.csv", index=False)
  for task, better in [
    ("celltransition", "higher is better; descendant_distance_*: lower is better; effective_descendants: descriptive"),
    ("extrapolation", "lower is better"),
  ]:
    task_scores = scores[scores["task_id"] == task]
    if not len(task_scores):
      continue
    table = task_scores.pivot(index="method_id", columns="metric_id", values="metric_value")
    print(f"\n{task} ({better})\n{table.round(3).to_string()}")
    # sanity checks on the controls
    if task == "celltransition" and "random_transition" in table.index:
      for method_id in table.index.drop("random_transition"):
        if not table.loc[method_id, "transition_accuracy"] > table.loc["random_transition", "transition_accuracy"]:
          print(f"WARNING: {method_id} does not beat random_transition on transition_accuracy")
    if task == "extrapolation" and "true_cells" in table.index:
      for method_id in table.index.drop("true_cells"):
        if not table.loc[method_id, "w_expression"] > table.loc["true_cells", "w_expression"]:
          print(f"WARNING: {method_id} beats true_cells on w_expression: check for leakage")
if (status["status"] != "ok").any():
  sys.exit("Some trajectory runs failed, see above")
