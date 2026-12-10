# Real-time spatial trajectories: proof of concept

A proof of concept of an [OpenProblems](https://openproblems.bio) benchmark on the Stereo-seq mouse embryo atlas ([MOSTA](https://db.cngb.org/stomics/mosta/), E9.5 to E16.5, 520,815 cells). It is built from plain Python scripts, one per step, following [`task_poc`](https://github.com/openproblems-bio/task_poc).

The repository has two parts:

1. **Label projection** runs end to end: hold out one timepoint, then predict the tissue of its cells from the other timepoints.
2. **Trajectory methods** (SOCS, STORIES) predict, for every cell, its descendants at the next timepoint. They run, but have no metric or controls yet.

```
scripts/fetch_dataset.py                           LaminDB -> data/stereoseq_mouseembryo_anndata.zarr
python/
  data_processors/process_dataset.py      dataset config -> train, test, solution (+ input for trajectories)
  methods/logistic_regression.py                   train, test -> predicted labels
  methods/socs.py                                  input -> coupling (own environment)
  methods/stories.py                               input -> coupling (own environment)
  control_methods/true_labels.py                   positive control
  control_methods/random_labels.py                 negative control
  metrics/accuracy.py                              solution, prediction -> score
  run_benchmark.py                                 runs the label projection benchmark
```

## Setup

```bash
brew install uv                     # or see docs.astral.sh/uv
uv run lamin login                  # API key from lamin.ai/settings
uv run lamin connect openproblems-bio/openproblems-staging
```

uv installs the pinned dependencies (`pyproject.toml`, `uv.lock`) the first time you `uv run` something.

## Get the data

```bash
uv run scripts/fetch_dataset.py
```

This downloads the full dataset (6.9 GB, artifact `RCzdRraGSJoykk200000`) to `data/`. If the download is interrupted, the store is left incomplete: run it again before using the data.

## Label projection

```bash
uv run python/run_benchmark.py
```

The processor reads 1,000 random cells per timepoint (the full dataset does not fit in memory) and holds out E12.5 as the test set. Both settings are at the top of `run_benchmark.py`. Outputs go to `output/python/`:

```
           dataset_id normalization_id           method_id metric_id  metric_value
stereoseq_mouseembryo   log_normalized         true_labels  accuracy         1.000
stereoseq_mouseembryo   log_normalized       random_labels  accuracy         0.074
stereoseq_mouseembryo   log_normalized logistic_regression  accuracy         0.516
```

The script fails unless the controls bracket the method: `random_labels < logistic_regression <= true_labels`.

| file | obs | layers | obsm | uns |
|---|---|---|---|---|
| `train.anndata.zarr` | `label`, `timepoint` | `counts`, `normalized` | `X_pca`, `spatial` | `dataset_id`, `normalization_id` |
| `test.anndata.zarr` | `timepoint` | `counts`, `normalized` | `X_pca`, `spatial` | `dataset_id`, `normalization_id` |
| `solution.anndata.zarr` | `label`, `timepoint` | `counts`, `normalized` | `X_pca`, `spatial` | dataset metadata |

`var` has `hvg` and `hvg_score` in all three.

## Trajectory methods

SOCS and STORIES need their own environments, with older anndata, pandas and zarr:

```bash
# SOCS: torch, POT, fugw, and a clone of the SOCS repository
git clone https://github.com/algo-bio-lab/SOCS tools/SOCS
uv venv tools/envs/socs --python 3.11
uv pip install -p tools/envs/socs torch pot fugw scikit-learn scipy "anndata<0.11" "numpy<2" "pandas<3" "zarr<3"

# STORIES: JAX 0.4.26 (use a GPU for full runs)
uv venv tools/envs/stories --python 3.11
uv pip install -p tools/envs/stories stories-jax "pandas<3" "zarr<3"
```

Make a small input (here 200 cells per timepoint), then run both methods:

```bash
T=output/python/trajectory_test
uv run python/data_processors/process_dataset.py --config resources/datasets/stereoseq_mouseembryo.json --cells_per_timepoint 200 \
  --output_input $T/input.anndata.zarr --output_train $T/train.anndata.zarr \
  --output_test $T/test.anndata.zarr --output_solution $T/solution.anndata.zarr

tools/envs/socs/bin/python python/methods/socs.py \
  --input $T/input.anndata.zarr --output $T/socs/prediction.anndata.zarr
tools/envs/stories/bin/python python/methods/stories.py \
  --input $T/input.anndata.zarr --output $T/stories/prediction.anndata.zarr \
  --checkpoint_dir $T/stories_checkpoint
```

The input has every kept cell, with `obs["time"]` (E9.5 becomes 9.5) and `obs["label"]`, and `obsm["X_pca"]` and `obsm["spatial"]`. It is written in a format that anndata 0.10 can read.

A prediction has `obsp["coupling"]`, a sparse cells × cells matrix: row *i* spreads cell *i* over its predicted descendants at the next timepoint, and sums to 1. `--coupling_k` sets how many descendants each row keeps.

What we know so far, from short test runs:

* SOCS maps tissues to themselves well above chance, but it can flip a section: E10.5 → E11.5 came out rotated by 180°. Check the orientation of its maps.
* STORIES needs a GPU for full training. On a CPU, a short run takes about 5 minutes and gives weak maps.
* SOCS builds dense matrices per timepoint, so keep it to a few thousand cells per timepoint.

## Next steps

* A metric for couplings, for example the share of descendant mass with the same tissue label, or how well spatial position is preserved.
* Controls for that metric: random descendants (negative), and descendants with the same label (positive).
* Add SOCS and STORIES to `run_benchmark.py`.
* Port to [`task_template`](https://github.com/openproblems-bio/task_template): every script becomes a Viash component with its own Docker image.

## License

MIT, see [LICENSE](LICENSE).
