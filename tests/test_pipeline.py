"""End to end on synthetic data: catalog -> cube -> table -> rolling forecast -> scores."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import base_frame, rolling
from src.evaluation.metrics import score_table
from src.features.build import build_cube, build_table
from src.models.zoo import Blend, Linear, LogRate, Residual, hgb
from src.spatial.grid import Grid
from tests.test_features import PB

MODELS = {"hist": lambda: LogRate("rate_long", 0.01), "linear": lambda: Linear(), "hgb": lambda: hgb(max_iter=20, min_samples_leaf=20),
          "residual": lambda: Residual(rounds=20, min_data_in_leaf=20), "blend": lambda: Blend([LogRate("_ka_55"), Linear()])}


@pytest.fixture(scope="session")
def table(synthetic):
    cube = build_cube(synthetic, Grid(5.0), 1990, 2005, boundaries=PB, sub_deg=2.5)
    return cube, build_table(cube, range(2000, 2007))


def test_end_to_end(table):
    cube, t = table
    years = [2004, 2005]
    pred = base_frame(cube, t, years)
    for k, v in rolling(t, MODELS, years).items():
        assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
        pred[k] = v
    s = score_table(pred, list(MODELS)).groupby("model").mean()
    # The synthetic world is 25 fixed clusters, so every model must find them.
    assert (s["roc_auc"] > 0.9).all() and (s["recall@5"] > 0.6).all()
    assert s["forecast_over_observed"].between(0.6, 1.5).all()


def test_forecast_year_has_features_but_no_label(table):
    _, t = table
    future = t[t["year"] == 2006]
    assert future["y"].isna().all() and future.drop(columns=["y", "count"]).notna().all().all()


def test_same_seed_same_forecast(table):
    _, t = table
    a, b = (rolling(t, {"m": MODELS["residual"]}, [2005])["m"] for _ in range(2))
    np.testing.assert_array_equal(a, b)
