# Spatiotemporal trajectory methods on the MOSTA mouse embryo

Wrappers that run SOCS and STORIES on the Stereo-seq mouse embryo atlas
(`data/data.txt`; E9.5–E16.5, one section per stage, 520k bins), written so
that more methods and a scoring step can be added later.

```
scripts/prepare_mosta.py   atlas -> one prepared input (shared cells, normalisation, PCA)
scripts/run_socs.py        SOCS:    one OT map per consecutive timepoint pair
scripts/run_stories.py     STORIES: one potential trained on all timepoints
scripts/common.py          the input/output contract both wrappers follow
scripts/benchmark_utils.py resource tracking (copied from the spatial-trajectory-benchmark pipeline)
envs/socs.yml, envs/stories.yml
```

## Run

```bash
export PYTHONNOUSERSITE=1          # ~/.local packages otherwise leak into the envs
cd /nfs/data3/mopitas/biohackathon/scripts
OUT=../output/mosta_brain_3k

# 1. input, in either env. SOCS needs subsampling: dense n x n matrices per timepoint.
conda run -n socs python prepare_mosta.py --annotations Brain \
    --max-cells-per-timepoint 3000 --output $OUT/input.h5ad

# 2. methods, each in its own env
conda run -n socs    python run_socs.py    --input $OUT/input.h5ad --output $OUT/socs.h5ad
conda run -n stories python run_stories.py --input $OUT/input.h5ad --output $OUT/stories.h5ad
```

STORIES needs a GPU in practice: on CPU, one step with the default batch
(1,000 cells per timepoint) took ~19 s, and the default runs up to 10,000 steps.
With our QOS (`daisybio`) that means `sbatch -p exbio-gpu-cuda13 --gres=gpu:a40:1`.
`shared-gpu` requires `--qos=limitgpus`. `--device auto` picks the GPU when the job has
one, and `--device cpu` forces CPU for like-for-like runtime comparisons.

SOCS runs on CPU (`--solver fugw_cpu`). It always runs all `--max-iters` iterations
(default 1000), at O(n³) cost per iteration. At 1,500 cells per stage, 1,000 iterations
took 1–4.5 min per pair on 32 threads. `--help` on each script lists every parameter,
with the source of each default.

SOCS source is not pip-installable. It is cloned at `/nfs/data3/mopitas/tools/SOCS`
(commit `bbf474a`) and loaded via `--socs-repo`.

## Contract

**Input** (`prepare_mosta.py`): `obs['time']` (float, 12.5), `obs['timepoint']` ('E12.5'),
`obs['cell_type']` (MOSTA `annotation`), `obsm['spatial']` (centred per timepoint;
the raw atlas places the eight sections side by side), `obsm['X_pca']` (one PCA over
all timepoints), `layers['counts']`, `X` log-normalised. Both methods read the same file,
so they see the same cells.

**Output**, one set per method run:

| file / key | content |
|---|---|
| `<name>.h5ad` `obsp['coupling']` | sparse cells × cells. Row *i* is cell *i*'s predicted descendants among the next timepoint's cells, and each row sums to 1. Every key below is derived from it. |
| `obs['t_next']` | time the row maps into (NaN at the last timepoint) |
| `obsm['fate_probs']`, `obs['fate']` | descendant cell-type distribution and its argmax |
| `<name>_transitions.csv` | per (t_source, source_type): mean descendant cell-type distribution, long format, with a `method` column so tables from different methods can be concatenated |
| `<name>_resources.json` | wall/CPU time, peak RSS/GPU per phase (`fit` = inference only) |
| `uns['<method>']`, `*['<method>_*']` | parameters, diagnostics, native outputs |

Output `.h5ad` files hold no genes. Join them to the input on `obs_names`.

How each method produces the coupling:
- **SOCS**: its own transport map, cut to the top `--coupling-k` entries per row and
  renormalised. `obs['coupling_mass_kept']` records how much mass the cut kept.
  `--save-tmaps DIR` writes the full maps.
- **STORIES**: the model predicts each cell's state at the next timepoint
  (`obsm['stories_X_pred']`). That prediction is spread evenly over its `--coupling-k`
  nearest observed cells. Native outputs: `obs['stories_potential']`, `obsm['stories_velocity']`.

## Caveats for scoring

- SOCS structures: the default is `--struct-key none`, because MOSTA has no
  hand-segmented contiguous structures of the kind SOCS was built for.
  `--struct-key cell_type` (all 24 tissue labels) produced mirrored maps in testing
  and also hands SOCS the labels the benchmark scores. STORIES never sees labels.
- Orientation: GW terms cannot tell a section from its mirror image or rotation.
  In the 1,500-cell test, SOCS mapped E10.5→E11.5 rotated by 180°
  (corr(y, descendant y) = −0.90). Score the spatial plausibility of the coupling,
  not only its cell types.
- Cross-stage expression signal is weak at bin level. Each stage is its own chip, and
  expression 1-NN between E10.5 and E11.5 matched the source's own type for only 25%
  of bins. The STORIES vignettes used Harmony-corrected PCs, which prepare_mosta.py
  does not do yet.
- PC counts follow each method's own examples: SOCS 50, STORIES 20 (`--n-pcs`).
- Coordinates are in atlas units, not µm.

## Methods
- [https://www.nature.com/articles/s41592-025-02855-4](STORIES)
