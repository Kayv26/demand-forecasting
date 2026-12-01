"""Leakage, metric and data tests.

    python -m pytest -q
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fc import metrics as M
from fc import models as F
from fc.data import load

ROOT = Path(__file__).resolve().parents[1]
H = 8


@pytest.fixture(scope="module")
def panel():
    if not (ROOT / "data" / "raw" / "sales data-set.csv").exists():
        pytest.skip("raw data not downloaded (see README: Reproduce)")
    return load()


# --- data ---------------------------------------------------------------------------------
def test_panel_shape_and_no_negative_demand(panel):
    assert panel.y.shape == (2660, 143)
    assert (panel.y >= 0).all() and np.isfinite(panel.y).all()
    assert len(panel.dates) == 143 and panel.dates.is_monotonic_increasing


# --- leakage ---------------------------------------------------------------------------------
@pytest.mark.parametrize("fn", [F.naive, F.seasonal_naive, F.seasonal_naive_adjusted])
def test_baselines_never_read_the_future(panel, fn):
    o = 110
    poisoned = panel.y.copy()
    poisoned[:, o + 1:] = np.nan                 # any read past the origin produces NaN
    assert np.isfinite(fn(poisoned, o, H)).all()


def test_feature_rows_identical_with_or_without_future_data(panel):
    o = 110
    full = F.make_rows(panel.y, [o], H, panel.keys, panel.dates, panel.holiday, with_target=False)
    cut = F.make_rows(panel.y[:, :o + 1], [o], H, panel.keys, panel.dates, panel.holiday, with_target=False)
    pd.testing.assert_frame_equal(full[F.FEATURES + ["level"]], cut[F.FEATURES + ["level"]])


def test_training_targets_never_exceed_origin(panel):
    o = 110
    rows = F.make_rows(panel.y[:, :o + 1], range(100, o), H, panel.keys, panel.dates, panel.holiday)
    assert (rows["origin"] + rows["h"]).max() <= o


# --- metrics -----------------------------------------------------------------------------------
def test_wape_and_bias_hand_example():
    a, p = np.array([100, 200, 300]), np.array([110, 180, 300])
    assert M.wape(a, p) == pytest.approx(30 / 600)
    assert M.bias(a, p) == pytest.approx(-10 / 600)


def test_pinball_is_zero_for_perfect_quantile():
    a = np.array([1.0, 2.0, 3.0])
    assert M.pinball(a, a, 0.9) == 0


def test_seasonal_naive_is_exactly_last_year(panel):
    o = 120
    sn = F.seasonal_naive(panel.y, o, H)
    assert np.allclose(sn[:, 0], panel.y[:, o + 1 - 52])


# --- published results -------------------------------------------------------------------------
@pytest.mark.skipif(not (ROOT / "outputs" / "results.json").exists(), reason="run backtest.py first")
def test_published_results_sane():
    r = json.loads((ROOT / "outputs" / "results.json").read_text())
    w = {m: v["wape"] for m, v in r["overall"].items()}
    assert w["LightGBM (global)"] < w["Naive (last week)"]
    assert 0.6 < r["interval_p10_p90"]["coverage"] < 0.95
