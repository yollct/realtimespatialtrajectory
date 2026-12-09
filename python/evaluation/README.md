# Metrics-only evaluation of SOCS, STORIES, stVCR and moscot on MOSTA

This folder evaluates the mappings the four trajectory methods already produced on the MOSTA mouse embryo atlas (Stereo-seq, E9.5 to E16.5, 1,000 bins per day). It follows `projects/hackathon/agent_instruction/AGENT_mouse_embryo_metrics.md`. It does not rerun, retrain or change any method.

**The main finding:** MOSTA has no independent ground truth of cell ancestry, so none of the spec's accuracy metrics (M01 to M14) can be computed on it. What is computed are descriptive proxies:
- **Spatial layout.** The three methods that use positions when mapping (SOCS, moscot, stVCR) keep the relative layout of each section: geometry correlation 0.87 to 0.93 on adjacent days.
- **Expression-only mapping.** The same predicted states matched on expression alone keep almost none of it (0.13 to 0.15).
- **STORIES' saved coupling** (built with CellRank) covers only 16% of the source bins, and its mass nearly vanishes when chained over several days.

Branch `mouse_embryo_metrics` (from `task_poc` at `6ff52b9`). Outputs go to `output/python/evaluation/`, which is gitignored.

## How to run

CPU only, about 6 minutes, from the repository root:

```bash
bash python/evaluation/run_all.sh
```

It runs three steps, each logged to `output/python/evaluation/logs/`:
1. The unit tests (`tests/`, 31 tests), in the benchmark environment `.venv`, with pytest and matplotlib added as a uv overlay (`uv run --frozen --no-sync --with pytest --with matplotlib`). The overlay leaves `pyproject.toml`, `uv.lock` and `.venv` untouched.
2. `recompute_stvcr_states.py`, in `tools/envs/stvcr`: stVCR's predicted states, from its saved model.
3. `run_evaluation.py`, in `.venv` plus matplotlib: every proxy, table and figure.

## Decisions

All decided on 2026-12-09.

| # | Decision | Reason |
|---|---|---|
| 1 | Code in the repo, in `python/evaluation/`, on a new local branch `mouse_embryo_metrics`; nothing pushed | Easy to share with the team later; no method code is touched |
| 2 | Primary mappings: each method's saved coupling ("native"). In addition, one shared expression-only OT adapter applied to STORIES and stVCR | The spec asks for the same adapter on both methods that predict states. STORIES' native coupling is mostly empty rows |
| 3 | stVCR's predicted states are recomputed from its saved model, with no training | stVCR saved its model but not its states. The recompute must reproduce the saved coupling (checks below) |
| 4 | M01 to M14 are pinned (deferred), not implemented | No independent references exist for MOSTA (see [Metric availability](#metric-availability)) |
| 5 | moscot: only the converged ε = 0.01 run (`trajectory/moscot_eps0.01/`) | The team default (ε = 0.001) converged on none of the 7 intervals; its costs went to −∞ |
| 6 | No bookkeeping metrics and no M15 (runtime/memory) | User decision. Retained mass, coverage and eligible counts remain as columns on each proxy row, as the spec requires for chained maps |
| 7 | Adapter: exact OT (`ot.emd`), uniform marginals, squared Euclidean cost / max, in the 20-PC shared space | No parameter to tune that could tilt the comparison; deterministic; the same solver stVCR's own pipeline uses |
| 8 | Spatial proxies use only distances within a section | Each day's section sits at its own offset in `obsm['spatial']`, so distances across sections mean nothing |
| 9 | Expression change in all 50 PCs (primary) and in the 20-PC shared space | SOCS and moscot optimised in the 50-PC space, so the 50-PC value is partly circular for them |
| 10 | Two source subsets per map: `own_eligible` (sources with mass in that mapping) and `shared_eligible` (sources with mass in all six method mappings) | Head-to-head comparisons must use the same sources; STORIES-native covers only 16% of them |
| 11 | Chained maps are never renormalised; rows that lose mass stay that way | The spec requires it. Retained mass is reported on each row |
| 12 | No tissue labels in any mapping or adapter | Labels are used only to describe the maps (PX08 to PX12). No pipeline used them: SOCS ran with `struct_key="none"`, stVCR with no cell-type prior |

## Data and runs

The input is `output/python/trajectory/input.anndata.zarr`:
- **Cells:** 8,000 bins, 1,000 at each of E9.5 to E16.5, drawn with seed 0.
- **Expression:** `obsm['X_pca']` has 50 PCs on 2,000 HVGs, fit on all cells, E16.5 included.
- **Positions:** `obsm['spatial']`, one section per day, placed side by side.
- **Labels:** `obs['label']`, 44 organ/tissue annotations, 12 to 25 per day.

A bin is a Stereo-seq spot of about 25 × 25 µm (bin50), not a cell.

| Mapping | Saved output | How the coupling was made |
|---|---|---|
| socs / native | `trajectory/socs/` | Native unbalanced fused-GW plan per pair (CPU), cut to the top 50 per row and renormalised |
| moscot / native_eps0.01 | `trajectory/moscot_eps0.01/` | Native fused-GW plan, ε = 0.01, converged on all 7 pairs, top 50 per row |
| stvcr / native | `trajectory/stvcr/` | ODE push, then exact OT on 0.5 spatial + 0.5 expression in stVCR's aligned frame (≤ 9 entries per row) |
| stories / native | `trajectory/stories/` | CellRank VelocityKernel on −∇J, only the t → t+1 block kept. 5,884 of 7,000 rows are empty |
| stvcr / adapter | recomputed states | The shared adapter on stVCR's pushed expression states |
| stories / adapter | `obsm['stories_X_pred']` | The shared adapter on STORIES' pushed states |
| random_transition / native | `trajectory/random_transition/` | Negative control: 50 random next-day bins per row |

Excluded: `trajectory/moscot/` (ε = 0.001, not converged).

## Mapping protocol

- **Validation.** Each saved coupling is checked:
  - shape 8000 × 8000;
  - the same cells as the input, in the same order;
  - finite and nonnegative;
  - nonzeros only from a day to the next day;
  - E16.5 rows empty;
  - `t_next` consistent.

  All five pass (`validation_report.json`).
- **Raw blocks.** The raw block T is the saved block in float64. SOCS and moscot rows were already cut to their 50 largest entries and renormalised when saved, so the untruncated T and true column masses are not available. stVCR loses nothing: its rows have at most 9 entries.
- **Row normalisation.** `P[i, j] = T[i, j] / Σ_j T[i, j]`. A row without mass stays zero, never uniform.
- **Chaining.** `P_{s,s+h} = P_{s,s+1} @ … @ P_{s+h-1,s+h}`, after aligning intermediate cell IDs, without renormalisation. That gives every start s and every horizon h = 1..7: 28 maps per mapping. All intervals are 1 day, so h is also the elapsed time in days.
- **Cross-check.** `same_label_mass` pooled over all adjacent rows with mass reproduces `transition_accuracy` from `python/metrics/celltransition.py` exactly (difference 0) for all five saved couplings.

## stVCR states recompute

`recompute_stvcr_states.py` runs the wrapper `python/methods/stvcr.py` unchanged, with the parameters saved in its output, with two substitutions:
- **No training.** `train_stvcr` is replaced by a stand-in that only applies the saved rigid transformation (`stvcr_celltransition_rigid.pt`), as `train_stvcr` does after training (`tools/stVCR/src/stvcr/training/train.py:102-108`). The wrapper then loads the saved model (`stvcr_celltransition_model.pt`).
- **Recording.** What the wrapper's `_push` returns is recorded: the pushed state of every cell and its log growth weight.

The pipeline runs twice. Results, from `output/python/evaluation/stvcr_states/stvcr_states_report.json`:

| Check | Result |
|---|---|
| V0 same cells, same order | pass |
| V1 shared-space scale = 32.158123 | pass (exact) |
| V2a deterministic (two runs identical) | pass |
| V2b stVCR `spatial_scale_factor` = 254.2469 | pass (exact) |
| V3 growth weights equal the saved ones | pass (max difference 1.4e-7) |
| V4 recomputed coupling = saved coupling | pass: 1,999 nonzeros per pair, 100% of rows with identical support, max difference 6.1e-7 (float32 rounding) |

The recomputed states are therefore the states behind stVCR's saved coupling.

## The shared adapter (`expr_ot_emd_uniform`)

The adapter is applied identically to STORIES and stVCR. For each pair of consecutive days:
- **Inputs:** the predicted state of every day-t bin and the observed day-t+1 bins.
- **Space:** `X_pca[:, :20] / 32.158123`, the space both methods were given.
- **Cost:** squared Euclidean distance, divided by its maximum.
- **Marginals:** uniform and balanced.
- **Solver:** exact `ot.emd`, no regularisation.

No labels, positions or growth weights are used. stVCR's growth weights (1.000 ± 0.007) are kept apart in `mapping_masses_rows.csv`. Raw T, P and the solver records are in `adapter/`.

How to read it: the adapter tests what each method's predicted expression alone implies about descendants. Uniform target marginals impose the observed composition of the next day, so its maps are not independent validation either.

## Metric availability

Also in `metric_availability.csv`.

| Metric | Status | Blocker |
|---|---|---|
| M01 to M03 (top-1, top-5, true-descendant probability) | not available, pinned | No cell-level ancestry: destructive, unpaired sections of different embryos; no barcodes, tracking or clones |
| M04, M05, M07 (lineage AUPRC, valid transition mass, edge F1) | not available, pinned | No curated, independently supported stage-specific lineage graph with assessed valid and invalid edges for the 44 labels |
| M06 (terminal fate accuracy) | not available, pinned | No per-cell terminal fate |
| M08 to M11 (expression RMSE and Pearson, spatial endpoint RMSE, spatial kNN) | not available, pinned | No true descendants, so no true descendant expression or coordinates |
| M12, M13 (structure mapping accuracy, effective structure number) | not available, pinned | Labels are organ/tissue names, not individual structures; no cross-time correspondence. The organ-level analogue is reported as proxies PX09 to PX12 |
| M14 (descendant composition JS) | not available, pinned | No independently known descendant composition for any source cohort |
| M15 (runtime and memory) | excluded by decision | Timings exist in each output's `uns['benchmark']` and in the SLURM logs if wanted later |

## Proxies

All proxies are descriptive, never accuracy. Each is computed on the sources with mass in the chosen subset. Barycentres are `P[i] @ Y / Σ P[i]`.

| ID | Name | Definition | Units |
|---|---|---|---|
| PX01, PX02 | `geometry_corr_{pearson,spearman}_proxy` | Correlation of pairwise source distances with pairwise barycentre distances, over all pairs | correlation |
| PX03 | `neighborhood_preservation_knn_proxy` | Mean overlap of the 15 nearest sources and the 15 nearest barycentres, self excluded, ties to the lower index. Chance is k/(n−1), which rises when few sources have mass, so read it against the control | fraction |
| PX04 | `similarity_transform_r2_proxy` | R² of the best rotation + scale + translation, with no reflection (the formula of `metrics/celltransition.py`) | R² |
| PX05, PX06 | `expression_change[_source_equal]_proxy` | ΣP‖q_i − q_j‖² / ΣP in 50 PCs; mass-weighted (spec) and source-equal | PC units² |
| PX07 | `expression_change_shared20_proxy` | PX05 in the 20-PC shared space | shared units² |
| PX08 | `same_label_mass_proxy` | Share of a source's mass on targets with its own tissue label. Label persistence, not an error rate: differentiation and renamed labels (Lung primordium → Lung) are expected | fraction |
| PX09, PX10 | `domain_coherence_forward_{mean,median}_proxy` | exp(entropy) of each source label's distribution over target labels | labels |
| PX11, PX12 | `domain_coherence_reverse_{mean,median}_proxy` | The same per target label, over source labels | labels |

## Results: adjacent intervals, mean of 7

**All sources with mass in each mapping (`own_eligible`).** Coverage is the share of source bins evaluated.

| Mapping | Geometry ρ (PX02) | kNN (PX03) | Similarity R² (PX04) | Expr. change 50 PCs (PX05) | Same label (PX08) | Descendant labels (PX09) | Coverage |
|---|---|---|---|---|---|---|---|
| socs / native | 0.866 | 0.301 | 0.752 | 312 | 0.336 | 4.87 | 1.00 |
| moscot / native_eps0.01 | 0.934 | 0.396 | 0.934 | 312 | 0.353 | 4.90 | 1.00 |
| stvcr / native | 0.915 | 0.283 | 0.927 | 313 | 0.366 | 4.44 | 1.00 |
| stvcr / adapter | 0.151 | 0.049 | 0.078 | 293 | 0.318 | 5.52 | 1.00 |
| stories / native | 0.091 | 0.333 | 0.065 | 261 | 0.521 | 2.57 | 0.16 |
| stories / adapter | 0.131 | 0.044 | 0.076 | 330 | 0.268 | 5.33 | 1.00 |
| random_transition (control) | −0.001 | 0.015 | 0.001 | 435 | 0.076 | 13.4 | 1.00 |

**The same 1,116 sources for every mapping (`shared_eligible`):** the bins with mass in STORIES-native, 24 to 559 per interval. With so few sources, chance kNN overlap is high: the random control scores 0.30.

| Mapping | Geometry ρ | kNN | Similarity R² | Expr. change | Same label | Descendant labels |
|---|---|---|---|---|---|---|
| socs / native | 0.827 | 0.624 | 0.698 | 331 | 0.564 | 2.64 |
| moscot / native_eps0.01 | 0.911 | 0.696 | 0.909 | 344 | 0.545 | 2.89 |
| stvcr / native | 0.897 | 0.701 | 0.903 | 359 | 0.555 | 2.32 |
| stvcr / adapter | 0.112 | 0.323 | 0.046 | 336 | 0.542 | 2.37 |
| stories / native | 0.091 | 0.333 | 0.065 | 261 | 0.521 | 2.57 |
| stories / adapter | 0.112 | 0.325 | 0.054 | 421 | 0.449 | 2.73 |
| random_transition (control) | 0.029 | 0.296 | 0.009 | 623 | 0.106 | 12.9 |

**Chained horizons** (`figures/proxies_vs_horizon_*.png`, values in `metrics_summary.csv`):
- Geometry preservation decays slowly for the spatial methods. From 1 to 7 days, moscot goes from 0.93 to 0.82, stVCR from 0.92 to 0.69, and SOCS from 0.87 to 0.67.
- Expression change and descendant-label spread grow with the horizon for every mapping.
- STORIES-native retains a mean row mass of 0.16 after 1 day, 0.06 after 2, 0.04 after 3, and below 0.01 from 5 days on. Its long-horizon proxies rest on very few sources.

**How to read this:**
- The native maps of the three spatial methods mainly keep layout because their objectives include positions.
- The adapter shows that the predicted expression of STORIES and stVCR, matched on expression alone, keeps tissue labels (0.27 to 0.32, against 0.08 for the control) but not layout.
- No single pooled ranking is made: the proxies measure different things, and none is accuracy.

## Outputs (`output/python/evaluation/`)

| File | Content |
|---|---|
| `metric_availability.csv` | Every metric: required reference, status, blocker |
| `metrics_long.csv` | One row per mapping × start × horizon × subset × proxy (the spec's columns plus `row_subset` and `metric_class`), and M01 to M14 rows marked `not_available` |
| `metrics_summary.csv` | Mean, SD, median, IQR, min, max over start intervals, per mapping, subset, proxy and horizon |
| `transition_matrices/` | Tissue transition matrices for all horizons, in long format (`domain_transition_long.csv`: mass S and source-equal M); one wide CSV per mapping and adjacent interval |
| `domain_coherence_per_label.csv` | Forward and reverse effective label numbers per label |
| `mapping_masses_rows.csv` | Per bin: row mass, `coupling_mass_kept`, `socs_row_mass`, `socs_hill1`, `moscot_row_mass`, `stvcr_growth` |
| `runs.csv`, `validation_report.json`, `commands.log` | Provenance, validation and cross-checks, command / git / package versions |
| `adapter/` | Raw T and P of every adapter block; solver records |
| `stvcr_states/` | Recomputed stVCR states (`stvcr_states.npz`), recomputed coupling, check report |
| `figures/` | Proxy heatmaps (both subsets), proxies vs horizon (both subsets), tissue transition heatmaps per mapping |

## Caveats

- **Single run.** One computational seed per method and one biological sample (one embryo section per day), so no replicate spread. Summaries vary over start intervals only.
- **Truncated couplings.** SOCS and moscot rows were cut to the top 50 entries before saving; kept mass is ≥ 0.9996 for SOCS and ≥ 0.992 for moscot.
- **`coupling_mass_kept` means different things.** For STORIES it is the CellRank mass that reached the next day; for the others, the share kept by the top-50 cut.
- **moscot costs.** moscot ε = 0.01 reports negative costs for the last two pairs (−66, −247) although it converged. They are recorded, not acted on.
- **Shared subset.** It is defined by STORIES-native and is small and uneven: 24 to 559 sources per adjacent interval, and 16 to 29 from 5 days on. The proxies stay computable there but are noisy, and chance-level kNN overlap is high.
- **PCA includes the extrapolation hold-out.** PCA and HVGs were fit on all 8,000 cells, E16.5 included. This matters for the separate extrapolation task, not here.
- **Coordinates are atlas units**, the bin grid, not µm.

## Future ideas and notes (pinned)

- **References that would unlock the pinned metrics:**
  - Lineage-traced or barcoded embryos with spatial readout, which give true descendant sets: M01 to M03, M06, M08 to M11, M14.
  - A curated, literature-supported stage-resolved tissue lineage graph with an assessed-edge mask (valid and known-invalid), not built from these maps: M04, M05, M07. The functions can then take an edge-list file.
  - Snapshot-local individual structure IDs, such as segmented organs or units, with cross-time correspondences: M12, M13.
- **Deferred unit tests** for M01 to M14 (identity map, one-to-many Top-k, M12 = 0 with M13 = 1, JS = 0 and 1, AP/F1 excluding unknown edges): implement them together with the functions.
- **M15 if wanted later.** The sources are `uns['benchmark']` (fit/predict/total seconds, `peak_rss_gb` of the method process) and the `sacct` and SLURM logs in `projects/hackathon/jobs/logs/`. Caveats:
  - GPU memory was never measured by the code; sacct samples a job-level maximum.
  - The STORIES and stVCR jobs ran two tasks each.
  - moscot's 61 GB is JAX preallocation.
  - SOCS ran 96 threads on 16 cores.
- **STORIES' coupling mode.** Its CellRank mode leaves 84% of rows empty. The wrapper's `mode="knn_pred"` (uniform over the 50 nearest observed bins to the pushed state) covers every row, and could be compared as another native config without retraining, from `stories_X_pred`.
- **Direct multi-step predictions.** From the saved STORIES checkpoint and stVCR model, as a separate sensitivity analysis next to chained maps. Keep them out of the same ranking.
- **Adapter variants.** An entropic variant (Sinkhorn, ε = 0.01) and a growth-weighted variant using `stvcr_growth`, reported separately.
- **Suggestion for the team.** Change moscot's default ε to 0.01 in `run_benchmark.py`: at 0.001 it does not converge on this data.
- **Other runs:**
  - SOCS's structure-aware mode (`struct_key`) needs individual structure labels, which MOSTA lacks; with tissue labels it would hand SOCS the labels the proxies describe.
  - More cells per day (SOCS tops out at a few thousand per day: dense n × n), several seeds and other embryo sections would give spread.
- **Housekeeping in the repo:**
  - `output/python/trajectory/scores.csv` holds only the control rows, because the tools ran as separate jobs; per-method scores are in each `*.score.json`.
  - The repository README still describes an older layout.
