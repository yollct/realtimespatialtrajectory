# Metrics-only evaluation of SOCS, STORIES, stVCR and moscot on MOSTA (v2)

This folder evaluates what the four trajectory methods already produced on the MOSTA mouse embryo atlas (Stereo-seq, E9.5 to E16.5, 1,000 bins per day). No method is retrained or changed (`python/methods/*` is untouched); everything is computed from saved outputs, models and checkpoints. Branch `mouse_embryo_metrics`; v1 is commit `3d83241`, its outputs are in `output/python/evaluation_v1/`. Outputs of v2 go to `output/python/evaluation/` (gitignored).

**What this evaluation can and cannot say.** MOSTA has no ground truth of which bin descends from which (destructive sections of different embryos), so none of the accuracy metrics M01 to M14 can be computed. Everything below is a **consistency proxy**: it describes how a mapping behaves (does it keep the layout of a section, the expression neighbourhoods, the tissue identity?), not whether it is right.

**Main findings (v2):**
- **STORIES now has a coupling of its own.** It is built by the paper's own procedure (push with the learned potential, then fused Gromov-Wasserstein matching) and covers 100% of the source bins, up from 16% with CellRank. It keeps part of each section's layout (Spearman 0.40, against 0.09 for CellRank and 0.87 to 0.93 for SOCS, moscot and stVCR), and is the most diffuse mapping: each bin spreads over about 128 target bins.
- **Spatial versus expression consistency.** SOCS, moscot and stVCR, whose matching uses positions directly, keep layout best. STORIES-FGW keeps expression neighbourhoods best (expression kNN 0.28, gene consistency 0.13), partly because diffuse maps average out noise.
- **Direct predictions: reconstruction is not forecasting.** On days seen in training, STORIES' predicted populations are almost indistinguishable from the observed day (half-size W2 0.152 against a floor of 0.143). On the held-out E16.5, copying E15.5 forward is closer (W2/spread 0.84) than STORIES (1.60) or stVCR (2.02); STORIES only pulls ahead when forecasting 5 or more days.

## Changes since v1

| Area | v1 | v2 |
|---|---|---|
| STORIES main mapping | CellRank coupling saved by the wrapper; 16% of rows | `stories/fgw`: one Euler step of the learned potential, then the paper's FGW matching against the next day; dense plan, 100% of rows (`stories_fgw_coupling.py`) |
| STORIES CellRank coupling | main | supplementary (`stories/cellrank`) |
| Expression-only adapters (STORIES, stVCR) | main | supplementary ablations (`stories/adapter`, `stvcr/adapter`), recomputed through the same pipeline |
| Finer ODE integration for STORIES | none | supplementary `stories/fgw_ode10` (10 Euler sub-steps of 0.1 day) |
| Metrics | PX01 to PX12 | plus PX13 to PX15 (expression kNN, expression distance correlation), PX16 (gene consistency), PX17 and PX18 (marker dynamics), DX01 (effective targets per source) |
| Direct predictions | none | DP01 to DP04 (W2, scaled W2, MMD², half-size W2) for STORIES and stVCR, reconstruction and held-out forecast (`run_direct_predictions.py`) |
| Shared bins | 1,116 (STORIES-CellRank rows) | all 7,000 source bins: every main mapping covers every row at every horizon |
| Columns | spec + `row_subset`, `metric_class` | plus `group` (main / supplementary) and `analysis` (population reconstruction / held-out forecast) |

## How to run

CPU only, about 30 minutes, from the repository root:

```bash
bash python/evaluation/run_all.sh
```

| Step | Script | Environment | Time |
|---|---|---|---|
| 1 | unit tests (`tests/`, 45 tests) | `.venv` + uv overlay (pytest, matplotlib) | 15 s |
| 2 | `stories_fgw_coupling.py --self_test`, then the full run | `tools/envs/stories` | 30 s + 3 min |
| 3 | `verify_stories_fgw.py` | `.venv` | 4 min |
| 4 | `recompute_stvcr_states.py --direct` | `tools/envs/stvcr` | 8 min |
| 5 | `run_evaluation.py` | `.venv` + matplotlib | 4 min |
| 6 | `run_direct_predictions.py` | `.venv` + matplotlib | 4 min |

The uv overlay (`uv run --frozen --no-sync --with ...`) leaves `pyproject.toml`, `uv.lock` and `.venv` untouched. Logs go to `output/python/evaluation/logs/`.

## Decisions

v1 decisions (2026-12-09) that still hold: code in `python/evaluation/` on `mouse_embryo_metrics`, nothing pushed; M01 to M14 pinned; moscot only at ε = 0.01 (the default ε = 0.001 converged on none of the 7 intervals); no bookkeeping metrics and no M15; spatial proxies use distances within a section only; chained maps are never renormalised; tissue labels are used only to describe maps, never to build them.

New in v2 (2026-12-09/10):

| # | Decision | Reason |
|---|---|---|
| 1 | Use the saved models; no retraining (user decision) | The coupling is a post-processing of the trained potential; the restore is checked against the saved outputs. A clean rerun is future work (below) |
| 2 | STORIES main prediction: one forward-Euler step of 1 day, as trained (user decision) | The potential was fit with exactly this step; the paper reports that 10 steps did not improve results. 10 sub-steps are reported as a supplementary ablation |
| 3 | STORIES coupling: the paper's matching notebook procedure (one balanced, uniform, non-debiased FGW solve per pair), with the run's settings, through the package's own loss function | Faithful to the paper and the package; debiasing changes a loss value, not a plan |
| 4 | The dense STORIES plan is the main coupling, not cut to the top 50 per row | At ε = 0.01 rows spread over 50 to 200 targets (median per day); a top-50 cut would drop a median of 9 to 45% of a row's mass, depending on the day (SOCS and moscot lose under 1% to it) |
| 5 | Expression metrics in `X_pca` (50 PCs, fit jointly on all days) as the common space; 20-PC shared space as sensitivity (PX07) | The same space for every method; the predicted states of STORIES and stVCR live in the first 20 PCs only, so the direct predictions use the 20-PC space |
| 6 | Gene metrics on the observed log-normalised expression of the 2,000 HVGs | The original expression is available for every bin; predicted states are not decoded to genes (20 PCs hold 36% of HVG variance and no loadings were saved) |
| 7 | Marker genes chosen once from the observed data (top 10 HVGs per tissue and day, ≥ 10 bins, detected in ≥ 25%) and shared by every method | No mapping influences the marker list (`markers.csv`) |
| 8 | Direct predictions: stVCR's growth weights, STORIES uniform; one global MMD bandwidth | As the methods produce them and as the team's extrapolation metric does; one bandwidth keeps values comparable across days |
| 9 | Commit v1 locally before changing it (user decision) | v1 stays recoverable (`3d83241`); v2 is not committed yet |

## Data and mappings

Input `output/python/trajectory/input.anndata.zarr`: 8,000 bins (1,000 per day, seed 0); `obsm['X_pca']` (50 PCs on 2,000 HVGs, fit on all bins, E16.5 included); `obsm['spatial']` (one section per day, side by side); `layers['normalized']` (log-normalised, 23,449 genes); `obs['label']` (44 tissues). A bin is a Stereo-seq spot of about 25 × 25 µm, not a cell.

| Group | Mapping | Source | How the coupling was made |
|---|---|---|---|
| main | socs / native | `trajectory/socs/` | unbalanced fused GW, top 50 per row |
| main | moscot / native_eps0.01 | `trajectory/moscot_eps0.01/` | fused GW, ε = 0.01, top 50 per row |
| main | stvcr / native | `trajectory/stvcr/` | ODE push, then exact OT on 0.5 spatial + 0.5 expression (≤ 9 entries per row) |
| main | stories / fgw | `evaluation/stories_fgw/` | one Euler step of the potential, then the paper's FGW matching; dense |
| main | random_transition (control) | `trajectory/random_transition/` | 50 random next-day bins per row |
| supplementary | stories / cellrank | `trajectory/stories/` | CellRank velocity kernel (v1's main STORIES mapping); 16% of rows |
| supplementary | stories / fgw_ode10 | `evaluation/stories_fgw_ode10/` | 10 Euler sub-steps of 0.1 day, same FGW |
| supplementary | stories / adapter, stvcr / adapter | computed | v1's expression-only exact OT on predicted states |

## STORIES coupling (`stories_fgw_coupling.py`)

**Procedure.** The saved checkpoints are hashed, copied, and restored read-only from the copy (`stories.tools.default_checkpoint_manager` and `SpaceTime.fit` are never called: both erase the folder). For each pair of days, every day-t bin is pushed one Euler step, `x − ∇J(x)` (the package's `ExplicitStep`), and the plan is taken from the package's own `stories.loss.quadratic_loss(debias=False)` by recording its solver output. The coupling is written in the benchmark format (`celltransition.anndata.zarr`), with rows scaled to sum to about 1.

**Settings, paper vs repository vs this evaluation:**

| Setting | Paper (Huizing et al., Nat Methods 23:522, 2025) | Repository (`cantinilab/stories` 0.1.1 = installed; `stories_reproducibility` notebook) | This evaluation |
|---|---|---|---|
| Prediction | one forward-Euler step of the time gap, teacher forcing; 10 steps did not help | `ExplicitStep`, `n_steps=1`, τ = time gap | the same, τ = 1 day; 10 sub-steps as supplementary |
| Expression | first PCs, divided by their maximum | `X_pca[:, :20] / max` | `X_pca[:, :20] / 32.158` (the run's) |
| Space | per section, centred, unit variance | per section, each axis divided by its std | the same (wrapper `_scale_space`) |
| Spatial weight α | 1e-3 in the case studies (5e-3 best in the benchmark) | package default 5e-3; the notebook uses the model's α | 1e-3, the value the run trained with |
| ε | 0.01 | 0.01, `relative_epsilon=False` | 0.01, absolute |
| Costs | squared Euclidean, (1 − α) linear + α quadratic | `PointCloud(scale_cost=1/√α)` and `1/(1 − α)` | the package's own function |
| Marginals | uniform (benchmark) | uniform | uniform, 1/1000 |
| Debiasing | in the training loss | the notebook's plan is not debiased | not debiased |
| Solver | entropic FGW | `GromovWasserstein(threshold=1e-3)`, ≤ 50 outer iterations, Sinkhorn inner | the same (ott-jax 0.4.6) |
| Coupling use | fate analyses use CellRank; FGW plans only in the evaluation notebooks | no plan utility | the notebook's FGW plan |

**Checks** (`stories_fgw/stories_fgw_report.json`, `verification_report.json`, `self_test.json`): all pass.

| Check | Result |
|---|---|
| Checkpoints | restored at the best steps 5364 and 3396; the originals' sha256 unchanged |
| Restore reproduces the saved outputs | potential, velocity and predictions within 8.6e-4. The saved GPU outputs themselves agree only to 1.1e-3 (TF32 matrix products), so the tolerance is twice that gap |
| Settings match the run | quadratic weight, ε, PCs, FGW on: yes |
| Same code path | the package's function and the notebook's explicit call give identical plans (difference 0) |
| Convergence and coverage | all 7 pairs converged (5 to 8 outer iterations, all inner Sinkhorn runs converged); 1,000 of 1,000 rows per pair; column marginals off by up to 4% (the package's Sinkhorn threshold) |
| float64 objective | ott's reported cost recomputed from the plan within 5.6e-4 (relative), with its entropy term ε·KL(T ‖ abᵀ) |
| Independent solver (POT) | POT's entropic FGW with ott's convention mapped (α′ = α/(2 − α), ε′ = 2ε/(2 − α)): total variation to ott's plan 0.007 and 0.005 (first and last pair) |
| Ordering | ott's plan has a lower objective than the product plan and v1's adapter plan on every pair |
| Self-test | a rotated, permuted toy section recovered 100%; with noisy expression, the spatial term lifts recovery from 18% to 86% |
| Determinism | two CPU runs give identical plans |

## stVCR states (`recompute_stvcr_states.py --direct`)

stVCR's wrapper runs unchanged, with training replaced by a stand-in that applies the saved rigid transformation; the saved models are then loaded. All checks pass (`stvcr_states/stvcr_states_report.json`): V0 to V4 as in v1 (the recomputed coupling equals the saved one, 100% identical support, max difference 6e-7), V5 (the 1-day pushes equal those states exactly), V6 (the rebuilt held-out model reproduces the saved E16.5 prediction within 3.6e-7, its weights within 2.5e-10, its spatial scale exactly).

## Metrics

### Coupling proxies (all mappings, h = 1 to 7 days)

Every row carries `coverage` (share of source bins evaluated) and `retained_mass` (mean row sum of the chained map); summaries add their minimum. b(Y) is the mass-weighted mean of a source's targets.

| ID | Metric (brief item) | Definition |
|---|---|---|
| PX01, PX02 | Global spatial layout correlation | Pearson / Spearman of pairwise source distances vs pairwise distances of the spatial barycentres (within sections) |
| PX03 | Spatial kNN preservation | overlap of the 15 nearest sources and the 15 nearest barycentres; chance k/(n−1) |
| PX04 | Spatial similarity R² | best rotation + scale + translation, no reflection (as `metrics/celltransition.py`) |
| PX05, PX06 | Transport-weighted transcriptomic change | ΣP‖q_i − q_j‖² / ΣP in `X_pca` (50 PCs); mass-weighted and source-equal. PX07: the same in the 20-PC space |
| PX13 | Transcriptomic kNN preservation | PX03 with expression (50 PCs) instead of positions |
| PX14, PX15 | Transcriptomic pairwise distance correlation | PX01, PX02 with expression (50 PCs) |
| PX16 | Gene-level consistency | per HVG detected in ≥ 5% of bins on both days: Pearson over sources of a bin's own expression vs its descendants' mean expression; median over genes |
| PX17 | Marker gene dynamics: retention | Σ s·d / Σ s² over (tissue, marker) of the source day; s = the tissue's marker specificity at day t, d = the same for its descendants. 1 = identity, 0 = all rows equal. Uses no target labels |
| PX18 | Marker gene dynamics: agreement | Pearson of d with the tissue's observed marker specificity on the target day. Uses target labels: a map that keeps every bin in its tissue scores about 1, so it is the gene-level counterpart of PX08 |
| PX08 | Same-tissue transport mass | share of a source's mass on targets with its own tissue label; label persistence, not an error rate |
| PX09 to PX12 | Effective tissue spread | exp(entropy) of each tissue's distribution over descendant (PX09, PX10) or ancestor (PX11, PX12) tissues |
| DX01 | (diagnostic) effective targets per source | exp(entropy) of each row: how diffuse a mapping is. Barycentre metrics (PX01 to PX04, PX13 to PX17) favour diffuse maps, which average out noise |

### Direct predictions (STORIES and stVCR, before any matching)

In the shared 20-PC space; lower is closer. `analysis`: **population reconstruction** (models fit on every day, so the target day was seen in training) or **held-out forecast** (models fit without E16.5, target E16.5; the PCA/HVG basis still includes E16.5). Baselines: `copy_forward` (the source day itself) and `split_half_floor` (two halves of the target day). SOCS and moscot predict no states: `not_applicable`.

| ID | Metric |
|---|---|
| DP01 | W2: exact 2-Wasserstein distance (`ot.emd2`, squared Euclidean) |
| DP02 | DP01 / RMS spread of the observed target: the team's `w_expression` (reproduced exactly on the saved E16.5 predictions: STORIES 1.5969, stVCR 2.0239) |
| DP03 | MMD²: unbiased, weighted, mean of Gaussian kernels at 0.5, 1, 2 × one global σ (median pairwise distance of the observed bins) |
| DP04 | W2 at half size, mean over 10 seeded splits; compare with `split_half_floor` |

## Metric availability

Unchanged from v1 (`metric_availability.csv`): M01 to M14 not available and pinned (no cell-level ancestry; no independent lineage graph; labels are tissues, not structures; no independent descendant composition); M15 excluded by decision. PX01 to PX18, DX01 and DP01 to DP04 are computed.

## Results

### Main mappings, adjacent days (mean of 7 intervals)

Own and shared bins are identical: every main mapping covers all 7,000 source bins, with retained mass 1.0, at every horizon.

| Mapping | Spatial layout ρ (PX02) | Spatial kNN (PX03) | Spatial R² (PX04) | Expr. change (PX05) | Expr. kNN (PX13) | Expr. distances ρ (PX15) | Gene consistency (PX16) | Marker retention (PX17) | Marker agreement (PX18) | Same tissue (PX08) | Tissue spread (PX09) | Targets per source (DX01) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| socs | 0.866 | 0.301 | 0.752 | 312 | 0.192 | 0.594 | 0.070 | 0.579 | 0.717 | 0.336 | 4.87 | 2.5 |
| moscot (ε 0.01) | 0.934 | 0.396 | 0.934 | 312 | 0.226 | 0.627 | 0.088 | 0.621 | 0.800 | 0.353 | 4.90 | 6.0 |
| stvcr | 0.915 | 0.283 | 0.927 | 313 | 0.144 | 0.570 | 0.057 | 0.658 | 0.832 | 0.366 | 4.44 | 1.0 |
| stories (FGW) | 0.402 | 0.090 | 0.361 | 337 | 0.283 | 0.658 | 0.125 | 0.591 | 0.813 | 0.258 | 7.64 | 128 |
| random control | −0.001 | 0.015 | 0.001 | 435 | 0.016 | 0.001 | 0.000 | 0.001 | −0.041 | 0.076 | 13.4 | 50 |

### Main mappings over 1 to 7 days (chained; `figures/proxies_vs_horizon_own_eligible.png`)

| Metric | moscot | stvcr | socs | stories (FGW) | control |
|---|---|---|---|---|---|
| Spatial layout ρ, 1 → 7 days | 0.93 → 0.82 | 0.92 → 0.69 | 0.87 → 0.67 | 0.40 → 0.01 | 0.00 |
| Expression kNN, 1 → 7 days | 0.23 → 0.18 | 0.14 → 0.04 | 0.19 → 0.08 | 0.28 → 0.17 | 0.016 |
| Marker retention, 1 → 7 days | 0.62 → 0.02 | 0.66 → 0.16 | 0.58 → 0.08 | 0.59 → 0.05 | 0.00 |
| Same tissue, 1 → 7 days | 0.35 → 0.05 | 0.37 → 0.14 | 0.34 → 0.13 | 0.26 → 0.09 | 0.06 to 0.08 |

STORIES' spatial consistency fades within 2 to 3 days of chaining; its expression consistency holds longest. Retained mass stays 1.0 for every main mapping.

### Direct predictions (`figures/direct_predictions.png`)

Population reconstruction, 1 day ahead (mean of 7 pairs):

| | W2 / spread (DP02) | MMD² (DP03) | Half-size W2 (DP04) |
|---|---|---|---|
| STORIES, 1 Euler step (as trained) | 0.48 | 0.002 | 0.152 |
| STORIES, 10 sub-steps | 1.07 | 0.148 | 0.310 |
| stVCR | 1.43 | 0.230 | 0.412 |
| copy forward (no dynamics) | 1.65 | 0.316 | 0.480 |
| floor (two halves of the observed day) | | | 0.143 |

Held-out forecast of E16.5 (W2 / spread):

| From | 15.5 (1 day) | 14.5 | 13.5 | 12.5 | 11.5 | 10.5 | 9.5 (7 days) |
|---|---|---|---|---|---|---|---|
| STORIES, held-out model | 1.60 | 1.59 | 1.50 | 1.46 | 1.45 | 1.53 | 1.53 |
| STORIES, held-out model, 10 sub-steps | 1.05 | 1.17 | 1.24 | 1.26 | 1.28 | 1.98 | 3.49 |
| stVCR, held-out model | 2.02 | 0.74 | 3.43 | 1.61 | 1.86 | 2.63 | 1.24 |
| copy forward | 0.84 | 1.63 | 0.98 | 1.39 | 2.66 | 3.51 | 3.65 |
| STORIES, model that saw E16.5 (reconstruction) | 0.51 | 0.62 | 0.76 | 0.87 | 0.95 | 1.05 | 1.18 |
| stVCR, model that saw E16.5 (reconstruction) | 1.10 | 1.63 | 1.32 | 1.34 | 1.96 | 1.93 | 0.68 |

How to read this:
- On days seen in training, STORIES reproduces the next day's population almost to the sampling floor: its training loss optimises exactly this match. That is population reconstruction, not validation.
- On the held-out day, both methods are further from E16.5 than E15.5 itself is, one day ahead. Further ahead, STORIES' forecast stays stable (about 1.5) while copying forward degrades: STORIES is clearly closer from E11.5 and earlier (5 to 7 days ahead), about level from E14.5, and further from E13.5 and E12.5. stVCR's forecasts vary strongly with the start day.
- 10 sub-steps help the held-out STORIES forecast up to 5 days but hurt reconstruction: the potential was calibrated for one step per day.

### Supplementary ablations (`supplementary/`, adjacent days)

| Mapping | Spatial layout ρ | Spatial kNN | Expr. kNN | Expr. distances ρ | Gene consistency | Same tissue | Targets per source | Coverage |
|---|---|---|---|---|---|---|---|---|
| stories / fgw (main, for reference) | 0.402 | 0.090 | 0.283 | 0.658 | 0.125 | 0.258 | 128 | 1.00 |
| stories / fgw_ode10 | 0.488 | 0.133 | 0.324 | 0.766 | 0.180 | 0.278 | 199 | 1.00 |
| stories / cellrank (v1 main) | 0.091 | 0.333 | 0.641 | 0.745 | 0.090 | 0.521 | 6.4 | 0.16 |
| stories / adapter (v1) | 0.131 | 0.044 | 0.186 | 0.611 | 0.047 | 0.268 | 1.0 | 1.00 |
| stvcr / adapter (v1) | 0.151 | 0.049 | 0.199 | 0.719 | 0.063 | 0.318 | 1.0 | 1.00 |

The spatial term of STORIES' FGW is what separates `stories/fgw` (0.40) from the expression-only adapter on the same pushed states (0.13). The CellRank coupling's high kNN and same-tissue values come from the 16% of bins it covers. The values of every mapping evaluated in v1 are reproduced exactly.

## Outputs (`output/python/evaluation/`)

| File | Content |
|---|---|
| `metrics_long.csv`, `metrics_summary.csv` | main mappings: one row per mapping × start × horizon × subset × metric; summaries over start days with mean and minimum coverage and retained mass |
| `supplementary/metrics_long_all.csv`, `metrics_summary_all.csv`, `figures/` | every mapping, main and supplementary |
| `direct_predictions_long.csv`, `direct_predictions_summary.csv`, `direct_predictions_report.json` | DP01 to DP04, baselines, the `w_expression` cross-check |
| `metric_availability.csv` | every metric, its reference, status and blocker |
| `markers.csv`, `gene_consistency_per_gene.csv` | the fixed marker list; per-gene PX16 on adjacent days |
| `transition_matrices/`, `domain_coherence_per_label.csv` | tissue transition matrices and per-tissue spread |
| `stories_fgw/` | plans, pushed states, checkpoint copies, reports; `stories_fgw_ode10/` the ablation's coupling |
| `stvcr_states/` | recomputed stVCR states, direct pushes, report |
| `adapter/` | v1 adapter plans (supplementary) |
| `figures/` | main heatmaps, proxies vs horizon, tissue transition heatmaps, direct predictions |
| `runs.csv`, `validation_report.json`, `mapping_masses_rows.csv`, `commands.log`, `logs/` | provenance and checks |

## Limitations

- **Consistency is not accuracy.** No metric here says which mapping is correct; they describe different behaviours, so no pooled ranking is made.
- **Reconstruction is not forecasting.** Every coupling and every reconstruction row used data that includes its target day. Only the E16.5 forecast rows are held out, and even there the PCA and HVGs were fit with E16.5.
- **The STORIES coupling is derived.** STORIES has no coupling of its own in the package; this is the matching from its training loss and the paper's evaluation notebook. It is entropic and very diffuse (about 128 targets per bin), which raises barycentre-based scores (expression kNN, gene consistency) and lowers spatial ones. Its column marginals are off by up to 4% (the package's Sinkhorn tolerance).
- **The methods match in different ways.** stVCR's coupling is an exact, near one-to-one OT match; SOCS and moscot are entropic and cut to 50 targets; STORIES is dense. Read every barycentre metric with DX01.
- **Gene metrics favour tissue persistence.** Marker agreement (PX18) uses target labels and rewards keeping bins in their tissue; marker selection favours strong markers, which pulls marker retention below 1 for every map.
- **Predicted states are not decoded to genes.** They live in 20 PCs (36% of HVG variance; no loadings saved), so gene metrics use the observed expression of the targets.
- **Multi-day STORIES pushes** repeat the one-day step without teacher forcing, which training never did.
- **One run.** One seed per method and one section per day: spread is over start days only.

## Future work (pinned)

- **Clean rerun (v3):** add a FGW coupling mode to the STORIES wrapper, have stVCR save its states, make ε = 0.01 moscot's default; refit PCA and HVGs without E16.5 for a truly held-out forecast; 3 seeds per method.
- **References that would unlock M01 to M14:** lineage-traced or barcoded embryos with spatial readout (M01 to M03, M06, M08 to M11, M14); a curated, independently supported tissue lineage graph with valid and invalid edges (M04, M05, M07); individual structure IDs with cross-time correspondence (M12, M13).
- **More ablations:** an exact (non-entropic) FGW plan for STORIES to separate its dynamics from the entropic blur; STORIES' FGW at the package default α = 5e-3.
- **Housekeeping:** `output/python/trajectory/scores.csv` holds only the control rows; the repository README describes an older layout.
