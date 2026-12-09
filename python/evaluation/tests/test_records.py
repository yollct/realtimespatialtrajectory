"""Availability table, metric rows, summary, run registry, and a small end-to-end smoke test."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import eval_config as cfg
import proxies as px
from couplings import adjacent_blocks, horizons
from records import COLUMNS, availability_table, metric_row, summarise


def test_availability_table():
  table = availability_table()
  reference = table[table["metric_id"].str.match(r"M(0[1-9]|1[0-4])$")]
  assert len(reference) == 14
  assert (reference["status"] == "not_available").all() and reference["blocker"].str.len().gt(20).all()
  m15 = table[table["metric_id"] == "M15"].iloc[0]
  assert m15["status"] == "excluded"
  assert (table[table["metric_id"].str.startswith(("PX", "DX"))]["status"] == "computed").all()
  assert set(table[table["metric_id"].str.startswith("DP")]["metric_id"]) == {"DP01", "DP02", "DP03", "DP04"}


def test_metric_row_schema_and_nulls():
  row = metric_row(metric_id="PX01", status="not_available", value=0.7, reason="no cells")
  assert list(row) == COLUMNS and row["value"] is None  # never a fake value
  assert metric_row(metric_id="PX01", status="ok", value=0.7)["value"] == 0.7
  with pytest.raises(ValueError):
    metric_row(status="maybe")
  with pytest.raises(ValueError):
    metric_row(status="ok", not_a_column=1)


def test_summarise_counts_only_ok_rows():
  rows = [metric_row(method="m", config="native", adapter="none", row_subset="own_eligible", metric_id="PX01",
                     metric_name="x", horizon_steps=1, status="ok", value=v, metric_class="proxy",
                     coverage=1.0, retained_mass=1.0) for v in (0.2, 0.4)]
  rows.append(metric_row(method="m", config="native", adapter="none", row_subset="own_eligible", metric_id="PX01",
                         metric_name="x", horizon_steps=1, status="not_available", metric_class="proxy",
                         coverage=0.0, retained_mass=0.0))
  summary = summarise(pd.DataFrame(rows, columns=COLUMNS))
  assert summary.loc[0, "n_total"] == 3 and summary.loc[0, "n_ok"] == 2
  assert np.isclose(summary.loc[0, "mean"], 0.3)


def test_run_registry():
  folders = {run.folder: run for run in cfg.RUNS}
  assert "moscot" not in folders and "moscot" in cfg.EXCLUDED_RUNS
  assert folders["moscot_eps0.01"].method == "moscot"
  assert folders["random_transition"].role == "control"
  main = {f"{r.method}/{r.config}" for r in cfg.RUNS if r.group == "main"}
  assert main == {"socs/native", "moscot/native_eps0.01", "stvcr/native", "stories/fgw", "random_transition/native"}
  assert folders["stories"].config == "cellrank" and folders["stories"].group == "supplementary"


def test_smoke_three_timepoints():
  """3 timepoints x 6 cells, through blocks, horizons and every proxy."""
  rng = np.random.default_rng(2)
  times = np.repeat([0.0, 1.0, 2.0], 6)
  C = np.zeros((18, 18))
  for t in range(2):
    src, tgt = np.arange(6) + 6 * t, np.arange(6) + 6 * (t + 1)
    C[np.ix_(src, tgt)] = rng.random((6, 6)) * (rng.random((6, 6)) > 0.5)
  C[0] = 0  # one source without descendants
  blocks = adjacent_blocks(sp.csr_matrix(C), times)
  maps = list(horizons(blocks))
  assert [(s, h) for s, h, _ in maps] == [(0, 1), (1, 1), (0, 2)]
  xy, q = rng.normal(size=(18, 2)), rng.normal(size=(18, 3))
  labels = np.array(list("AABBCC") * 3)
  for _, _, block in maps:
    has = block.row_mass > 0
    P, src, tgt = block.P[has], block.src[has], block.tgt
    bary = px.barycentres(P, xy[tgt])
    assert np.isfinite(bary).all()
    assert px.geometry_correlation(xy[src], bary)["n_pairs"] > 0
    assert px.knn_overlap(xy[src], bary)[0] is not None
    assert px.expression_change(P, q[src], q[tgt])["mass_weighted"] >= 0
    S, *_ = px.domain_matrices(P, labels[src], labels[tgt])
    assert np.isclose(S.sum(), P.sum())
