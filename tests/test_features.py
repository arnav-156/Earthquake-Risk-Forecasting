import numpy as np
import pandas as pd
import pytest

from src.features.build import FEATURES, GROUPS, build_cube, build_table, window_index
from src.spatial.grid import Grid

PB = pd.DataFrame({"lon1": [0.0, 50.0], "lat1": [0.0, 10.0], "lon2": [1.0, 51.0], "lat2": [1.0, 11.0],
                   "length_km": [150.0, 150.0], "speed": [50.0, 20.0], "cls": ["SUB", "OSR"]})


@pytest.fixture(scope="module")
def base(synthetic):
    return table(synthetic)


def table(cat, target=2002, last=2005):
    return build_table(build_cube(cat, Grid(5.0), 1990, last, boundaries=PB, sub_deg=2.5), range(target, target + 1))


def test_every_feature_is_produced_once():
    assert len(FEATURES) == len(set(FEATURES)) == sum(map(len, GROUPS.values()))


def test_rewriting_the_future_changes_no_feature(synthetic, base):
    """The leakage test: replace everything from the target year on, features must be identical."""
    a = base
    future = synthetic["time"].dt.year >= 2002
    changed = synthetic.copy()
    rng = np.random.default_rng(9)
    changed.loc[future, "latitude"] = rng.uniform(-80, 80, future.sum())
    changed.loc[future, "longitude"] = rng.uniform(-180, 180, future.sum())
    changed.loc[future, "mag"] = 8.0
    b = table(changed)
    pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES])
    assert not np.array_equal(a["y"], b["y"])  # the label did react, so the test has power
    # Deleting the future entirely must not matter either.
    c = table(synthetic[~future], last=2001)
    pd.testing.assert_frame_equal(a[FEATURES], c[FEATURES])
    assert c["y"].isna().all()


def test_past_events_do_change_features(synthetic, base):
    changed = synthetic.copy()
    changed.loc[changed["time"].dt.year == 2001, "mag"] = 7.5
    assert not base[FEATURES].equals(table(changed)[FEATURES])


def test_counts_match_direct_computation(synthetic, base):
    d, g = base, Grid(5.0)
    big = synthetic[synthetic["mag"] >= 5.5]
    cell, year = g.index(big["latitude"], big["longitude"]), big["time"].dt.year.to_numpy()
    for name, lo in (("prev1", 2001), ("roll3", 1999), ("roll5", 1997), ("roll10", 1992)):
        want = np.bincount(cell[(year >= lo) & (year < 2002)], minlength=g.n) / (2002 - lo)
        assert d[name].to_numpy() == pytest.approx(want, abs=1e-6)
    assert d["count"].to_numpy() == pytest.approx(np.bincount(cell[year == 2002], minlength=g.n))


def test_window_anchor():
    t = pd.Series(pd.to_datetime(["2020-06-30", "2020-07-01"], utc=True))
    assert window_index(t, 7).tolist() == [2019, 2020]
    assert window_index(t, 1).tolist() == [2020, 2020]


def test_deterministic(synthetic, base):
    pd.testing.assert_frame_equal(base, table(synthetic))


def test_too_little_history_is_refused(synthetic):
    with pytest.raises(ValueError):
        table(synthetic, target=1995)
