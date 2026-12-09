"""The metric catalogue, the rows of metrics_long.csv and their summary.

Status values (the spec's): ok, not_available (missing data or truth), not_applicable
(unsupported task), failed (execution error). A value is kept only when the status is ok;
otherwise it is null, never 0.
"""

import numpy as np
import pandas as pd

STATUSES = ("ok", "not_available", "not_applicable", "failed")

# the spec's suggested columns, plus row_subset (which source cells), metric_class, group (main or
# supplementary) and analysis (population reconstruction or held-out forecast)
COLUMNS = [
  "method", "config", "seed", "sample_id", "source_time", "target_time", "horizon_steps",
  "elapsed_time", "metric_id", "metric_name", "value", "direction", "status", "reference_type",
  "n_eligible", "n_evaluated", "coverage", "retained_mass", "units", "adapter", "reason",
  "row_subset", "metric_class", "group", "analysis",
]
RECONSTRUCTION = "population_reconstruction"  # the target day was in the data the method was fit on
FORECAST = "heldout_forecast"  # the target day was held out of training (PCA/HVG basis not held out)

NO_ANCESTRY = (
  "MOSTA sections are destructive, unpaired snapshots of different embryos: no cell-level "
  "ancestry (no lineage barcodes, tracking or clones) exists to define true descendants"
)
NO_LINEAGE_GRAPH = (
  "no curated, independently supported stage-specific lineage graph with assessed valid and "
  "invalid edges exists for the 44 MOSTA tissue labels"
)
NO_STRUCTURES = (
  "MOSTA labels are organ/tissue names, not snapshot-local individual structures (single "
  "airways, glomeruli), and no cross-time structure correspondence exists"
)

# id, name, direction, required reference, blocker (None = computed here)
REFERENCE_METRICS = [
  ("M01", "top1_descendant_accuracy", "higher", "true descendant sets", NO_ANCESTRY),
  ("M02", "top5_descendant_accuracy", "higher", "true descendant sets", NO_ANCESTRY),
  ("M03", "true_descendant_probability", "higher", "true descendant sets", NO_ANCESTRY),
  ("M04", "celltype_transition_auprc", "higher", "independently assessed valid and invalid lineage edges", NO_LINEAGE_GRAPH),
  ("M05", "valid_transition_mass", "higher", "independent stage-specific lineage constraints", NO_LINEAGE_GRAPH),
  ("M06", "terminal_fate_accuracy", "higher", "independent terminal fate per source cell", NO_ANCESTRY + "; no per-cell terminal fate either"),
  ("M07", "lineage_edge_f1", "higher", "independent directed lineage graph", NO_LINEAGE_GRAPH),
  ("M08", "expression_rmse", "lower", "true descendant expression", NO_ANCESTRY),
  ("M09", "expression_pearson", "higher", "true descendant expression", NO_ANCESTRY),
  ("M10", "spatial_endpoint_rmse", "lower", "true descendant coordinates", NO_ANCESTRY),
  ("M11", "spatial_knn_overlap", "higher", "true future neighbourhoods", NO_ANCESTRY),
  ("M12", "structure_mapping_accuracy", "higher", "true cross-time structure correspondence", NO_STRUCTURES),
  ("M13", "effective_descendant_structure_number", "reference-dependent", "snapshot-local anatomical structure labels",
   NO_STRUCTURES + "; the organ-level analogue is reported as domain_coherence proxies (PX09-PX12)"),
  ("M14", "descendant_composition_js", "lower", "independent source-cohort fate distribution",
   "no independently known descendant composition for any source cohort (target proportions imposed by OT are not independent)"),
]
EXCLUDED_METRICS = [
  ("M15", "runtime_and_peak_memory", "lower", "actual timing/resource measurements",
   "excluded by decision of the user (2026-12-09); per-run timings exist in uns['benchmark'] of each output and in the SLURM logs"),
]

# id, name, units, definition
PROXIES = [
  ("PX01", "geometry_corr_pearson_proxy", "correlation",
   "Pearson r of pairwise source distances vs pairwise distances of mapped target barycentres (within-section positions)"),
  ("PX02", "geometry_corr_spearman_proxy", "correlation", "Spearman rho of the same distances"),
  ("PX03", "neighborhood_preservation_knn_proxy", "fraction",
   "mean overlap of the k=15 nearest sources and the k nearest barycentres; random ~ k/(n-1)"),
  ("PX04", "similarity_transform_r2_proxy", "R^2",
   "R^2 of the best rotation + scale + translation from sources to barycentres (no reflection; as metrics/celltransition.py)"),
  ("PX05", "expression_change_proxy", "X_pca units^2 (50 PCs)", "sum_ij P_ij ||q_i - q_j||^2 / sum_ij P_ij"),
  ("PX06", "expression_change_source_equal_proxy", "X_pca units^2 (50 PCs)", "mean over sources of their conditional expression change"),
  ("PX07", "expression_change_shared20_proxy", "shared-space units^2 (20 PCs / 32.158)",
   "PX05 in the 20-PC space the predicted states live in"),
  ("PX08", "same_label_mass_proxy", "fraction of row mass",
   "mean share of a source's mass on targets with its own tissue label; label persistence, not an error rate"),
  ("PX09", "domain_coherence_forward_mean_proxy", "effective number of labels",
   "mean over source labels of exp(entropy) of their descendant-label distribution (organ level, not M13)"),
  ("PX10", "domain_coherence_forward_median_proxy", "effective number of labels", "median of the same"),
  ("PX11", "domain_coherence_reverse_mean_proxy", "effective number of labels",
   "mean over target labels of exp(entropy) of their ancestor-label distribution"),
  ("PX12", "domain_coherence_reverse_median_proxy", "effective number of labels", "median of the same"),
  ("PX13", "expression_knn_preservation_proxy", "fraction",
   "PX03 in expression: overlap of the k=15 nearest sources in X_pca (50 PCs) and the k nearest expression barycentres"),
  ("PX14", "expression_distance_corr_pearson_proxy", "correlation",
   "Pearson r of pairwise source distances in X_pca (50 PCs) vs pairwise distances of the expression barycentres"),
  ("PX15", "expression_distance_corr_spearman_proxy", "correlation", "Spearman rho of the same distances"),
  ("PX16", "gene_consistency_proxy", "median Pearson r over genes",
   "per HVG detected in >=5% of bins on both days: Pearson r over sources of own expression vs descendants' mean expression; median"),
  ("PX17", "marker_retention_proxy", "regression slope",
   "sum s*d / sum s^2 over (tissue, marker) of the source day: s = source specificity, d = descendants' specificity; 1 identity, 0 uniform"),
  ("PX18", "marker_agreement_proxy", "correlation",
   "Pearson r of the descendants' marker specificity vs the observed specificity of the same tissue on the target day (uses target labels)"),
  ("DX01", "effective_targets_per_source", "effective number of target cells",
   "mean over sources of exp(entropy) of the row: how diffuse the mapping is (read barycentre metrics with it)"),
]
PROXY_BY_ID = {p[0]: p for p in PROXIES}

# direct predictions of STORIES and stVCR, before any matching (run_direct_predictions.py); lower = closer
DIRECT_METRICS = [
  ("DP01", "w2_expression_direct", "shared-space units (20 PCs / 32.158)",
   "exact 2-Wasserstein distance between the predicted and the observed states of the target day"),
  ("DP02", "w2_expression_direct_scaled", "W2 / RMS spread of the observed target",
   "DP01 divided by the observed target's RMS spread, the scaling of python/metrics/extrapolation.py (w_expression)"),
  ("DP03", "mmd2_expression_direct", "squared MMD",
   "unbiased weighted squared MMD, mean of Gaussian kernels at 0.5, 1, 2 x one global sigma"),
  ("DP04", "w2_expression_direct_half", "shared-space units (20 PCs / 32.158)",
   "W2 of a half-size sample of the predictions vs half of the target, mean over 10 seeded splits; floor = half vs half"),
]


def availability_table():
  """metric_availability.csv: every metric, its required reference, availability and blocker."""
  rows = []
  for metric_id, name, direction, reference, blocker in REFERENCE_METRICS:
    rows.append(dict(metric_id=metric_id, metric_name=name, direction=direction, required_reference=reference,
                     available=False, status="not_available", decision="pinned (deferred)", blocker=blocker))
  for metric_id, name, direction, reference, reason in EXCLUDED_METRICS:
    rows.append(dict(metric_id=metric_id, metric_name=name, direction=direction, required_reference=reference,
                     available=False, status="excluded", decision="excluded", blocker=reason))
  for metric_id, name, units, definition in PROXIES:
    rows.append(dict(metric_id=metric_id, metric_name=name, direction="descriptive",
                     required_reference="none (descriptive proxy; not a substitute for missing accuracy)",
                     available=True, status="computed", decision="computed", blocker=definition))
  for metric_id, name, units, definition in DIRECT_METRICS:
    rows.append(dict(metric_id=metric_id, metric_name=name, direction="lower",
                     required_reference="the observed target day (population level, no cell correspondence)",
                     available=True, status="computed (STORIES, stVCR); not_applicable (SOCS, moscot: no dynamics)",
                     decision="computed", blocker=definition))
  return pd.DataFrame(rows)


def metric_row(**values):
  """One row of metrics_long.csv; columns not given are null. A value is kept only if status is ok."""
  status = values.get("status")
  if status not in STATUSES:
    raise ValueError(f"status must be one of {STATUSES}, not {status!r}")
  row = {column: None for column in COLUMNS}
  unknown = set(values) - set(COLUMNS)
  if unknown:
    raise ValueError(f"unknown columns {sorted(unknown)}")
  row.update(values)
  if status != "ok":
    row["value"] = None
  return row


def summarise(long_df):
  """Per method, config, row subset, metric and horizon: statistics over the start intervals.

  Only ok rows count; n_ok and n_total say how many intervals that is. One run per method
  (one computational seed, one biological sample), so the spread is over intervals only."""
  proxies = long_df[long_df["metric_class"].isin(["proxy", "diagnostic"])].copy()
  proxies["ok"] = proxies["status"] == "ok"
  keys = ["group", "method", "config", "adapter", "row_subset", "metric_id", "metric_name", "horizon_steps"]
  rows = []
  for key, group in proxies.groupby(keys, dropna=False, sort=True):
    values = group.loc[group["ok"], "value"].astype(float)
    rows.append({
      **dict(zip(keys, key)),
      "n_total": len(group),
      "n_ok": len(values),
      "mean": values.mean() if len(values) else np.nan,
      "sd": values.std(ddof=1) if len(values) > 1 else np.nan,
      "median": values.median() if len(values) else np.nan,
      "q25": values.quantile(0.25) if len(values) else np.nan,
      "q75": values.quantile(0.75) if len(values) else np.nan,
      "min": values.min() if len(values) else np.nan,
      "max": values.max() if len(values) else np.nan,
      "mean_coverage": group["coverage"].astype(float).mean(),
      "min_coverage": group["coverage"].astype(float).min(),
      "mean_retained_mass": group["retained_mass"].astype(float).mean(),
      "min_retained_mass": group["retained_mass"].astype(float).min(),
    })
  return pd.DataFrame(rows)
