import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import rolling
from src.evaluation.metrics import area_skill, calibration, calibration_line, compare, score_year, top_weights


def test_top_weights_without_ties_is_a_hard_cut():
    s = np.arange(100.0)
    w = top_weights(s, 0.05)
    assert w.sum() == 5 and (w[-5:] == 1).all()


def test_ties_equal_the_mean_over_random_orderings():
    rng = np.random.default_rng(0)
    s, y = np.repeat([3.0, 2.0, 0.0], [2, 6, 92]), (rng.random(100) < .3).astype(float)
    exact = (top_weights(s, 0.05) * y).sum()
    mc = np.mean([y[np.lexsort((rng.random(100), -s))[:5]].sum() for _ in range(20000)])
    assert exact == pytest.approx(mc, abs=0.03)


def test_metrics_are_distinct_quantities():
    d = pd.DataFrame({"y": [1, 1, 0, 0] * 25, "count": [9, 1, 0, 0] * 25, "area": [1.0, 3.0, 1.0, 1.0] * 25})
    p = np.tile([.9, .1, .05, .01], 25)
    m = score_year(d, p)
    assert m["recall@5"] == pytest.approx(5 / 50)
    assert m["event_cov@5"] == pytest.approx(45 / 250)
    assert m["area_recall@5"] == pytest.approx(0.05 * 150 / 50)


def test_area_skill_bounds():
    y, a = np.array([1, 0, 0, 0] * 50), np.ones(200)
    assert area_skill(y + 0.0, y, a) > 0.87
    assert area_skill(np.random.default_rng(0).random(200), y, a) == pytest.approx(.5, abs=.12)


def test_calibration_recovers_truth():
    rng = np.random.default_rng(0)
    p = rng.beta(.3, 8, 200_000)
    y = (rng.random(len(p)) < p).astype(float)
    a, b = calibration_line(y, p)
    assert a == pytest.approx(0, abs=.06) and b == pytest.approx(1, abs=.04)
    c = calibration(y, p)
    assert ((c["forecast"] - c["observed"]).abs() < 4 * c["se"]).all()


def test_compare_detects_better_model_and_is_null_for_itself():
    rng = np.random.default_rng(0)
    n = 4000
    p = rng.beta(.5, 5, n)
    d = pd.DataFrame({"year": np.repeat(np.arange(8), n // 8), "lat": rng.uniform(-90, 90, n),
                      "lon": rng.uniform(-180, 180, n), "y": (rng.random(n) < p) * 1.0, "good": p, "flat": p.mean()})
    r = compare(d, "good", "flat", 300)
    assert r["igpc_lo"] > 0 and compare(d, "good", "good", 50)["igpc"] == 0


def test_rolling_never_trains_on_target_or_later():
    seen = []

    class Spy:
        def fit(self, df, w):
            self.last = df["year"].max()
            return self

        def predict(self, df):
            seen.append((self.last, df["year"].min()))
            return np.zeros(len(df))

    t = pd.DataFrame({"year": np.repeat(np.arange(2000, 2010), 3), "ka_m5": 1.0, "y": 0.0})
    rolling(t, {"m": Spy}, [2005, 2006, 2007])
    assert seen == [(2004, 2005), (2005, 2006), (2006, 2007)]
    with pytest.raises(ValueError):
        rolling(t, {"m": Spy}, [2005], frozen_train=(2000, 2005))


def test_thinning_keeps_positives_and_total_weight():
    from src.models.zoo import thin
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"ka_m5": rng.choice([0.0, 1.0], 50_000, p=[.8, .2]), "y": rng.random(50_000) < .01})
    t, w = thin(d, seed=1)  # a seed other than the data seed, or the draws coincide
    assert t["y"].sum() == d["y"].sum() and len(t) < .3 * len(d)
    assert w.sum() == pytest.approx(len(d), rel=.03)
