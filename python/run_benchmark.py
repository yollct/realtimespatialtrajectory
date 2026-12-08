"""Run the whole benchmark on one dataset: split, methods, controls and metrics.

The dataset is the Stereo-seq mouse embryo atlas (E9.5 to E16.5). The cells of one timepoint
are held out, and methods predict their tissue annotation from the other timepoints.

Every step is a separate script that reads and writes files, so that each one can be run
(and debugged) on its own. Run from the root of the repository, after fetching the dataset:

    uv run scripts/fetch_dataset.py
    uv run python/run_benchmark.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

dataset = "data/stereoseq_mouseembryo_anndata.zarr"
# the full dataset has 520,815 cells: develop on a stratified subsample
cells_per_timepoint = 1000
test_timepoint = "E12.5"
out = Path("output/python")
out.mkdir(parents=True, exist_ok=True)

# the template sets this on the docker image of every component: anndata then writes
# zarr v3 stores with sharded arrays, i.e. fewer, larger files
env = os.environ | {"ANNDATA_AUTO_SHARD_ZARR_V3": "1"}


def run(script, **arguments):
  """Run one step of the benchmark, as `python python/<script> --name value ...`."""
  cmd = [f"python/{script}"]
  for name, value in arguments.items():
    cmd += [f"--{name}", str(value)]
  print(f"\n>> python {' '.join(cmd)}", flush=True)
  subprocess.run([sys.executable, *cmd], check=True, env=env)


run(
  "data_processors/process_stereoseq_mouseembryo.py",
  input=dataset,
  cells_per_timepoint=cells_per_timepoint,
  test_timepoint=test_timepoint,
  output_train=out / "train.anndata.zarr",
  output_test=out / "test.anndata.zarr",
  output_solution=out / "solution.anndata.zarr",
)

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

# combine the score files into one long table, one row per metric value
rows = []
for score_file in score_files:
  score = json.loads(score_file.read_text())
  for metric_id, metric_value in zip(score["metric_ids"], score["metric_values"]):
    rows.append({
      "dataset_id": score["dataset_id"],
      "normalization_id": score["normalization_id"],
      "method_id": score["method_id"],
      "metric_id": metric_id,
      "metric_value": metric_value,
    })
scores = pd.DataFrame(rows)
scores.to_csv(out / "scores.csv", index=False)
print(f"\n{scores.to_string(index=False)}")

# sanity check: the controls should bracket the method
accuracy = scores[scores["metric_id"] == "accuracy"].set_index("method_id")["metric_value"]
if accuracy["true_labels"] != 1:
  sys.exit(f"true_labels should score 1, got {accuracy['true_labels']}")
if not accuracy["random_labels"] < accuracy["logistic_regression"] <= accuracy["true_labels"]:
  sys.exit("Expected random_labels < logistic_regression <= true_labels")
print("\nThe controls bracket the method.")
