"""Phase 2: frozen Phase 1 files, data vintage, strain features, catalog matching and prospective records."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import ROOT, load_config
from src.phase2.acquire import P2, parse_ndk
from src.phase2.catalogs import harmonised, load_gcmt, load_iscgem, match, round1
from src.phase2.strain import STRAIN, load_gsrm, strain_features
from src.spatial.grid import Grid

NDK = """MLI  1976/01/01 01:29:39.6 -28.61 -177.64  59.0 6.2 0.0 KERMADEC ISLANDS REGION
M010176A         B:  0    0   0 S:  0    0   0 M: 12   30 135 CMT: 1 BOXHD:  9.4
CENTROID:     13.8 0.2 -29.25 0.02 -176.96 0.01  47.8  0.6 FREE O-00000000000000
26  7.680 0.090  0.090 0.060 -7.770 0.070  1.390 0.160  4.520 0.160 -3.260 0.060
V10   8.940 75 283   1.260  2  19 -10.190 15 110   9.560 202 30   93  18 60   88
"""


TEXT = {".py", ".csv", ".json", ".yaml", ".md", ".txt", ".js", ".html", ".geojson", ""}


def digest(path: Path) -> str:
    """Git may change line endings of text files on checkout, so those are compared with LF."""
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if path.suffix in TEXT else data).hexdigest()


def test_phase1_files_are_unchanged():
    """The list was made from the contents of commit e98a1ab. It covers the Phase 1 code, data, model, 2027 forecast, result tables and saved predictions."""
    seen = 0
    for line in (ROOT / "configs" / "phase1_freeze.sha256").read_text().splitlines():
        want, name = line[:64], line[66:]
        path = ROOT / name
        if not path.exists() and "/predictions/" in name:
            continue  # not in git; rebuilt by the Phase 1 backtest
        assert digest(path) == want, name
        seen += 1
    assert seen >= 135


def test_downloads_match_manifest():
    m = json.loads((P2 / "manifest.json").read_text())
    assert {"gsrm_v2.1.parquet", "gcmt.parquet", "iscgem.parquet"} <= set(m)
    for name, info in m.items():
        if (P2 / name).exists():
            assert digest(P2 / name) == info["sha256"], name


def test_strain_model_predates_every_test_year():
    """Release date in the header of the raw file: v2.1 on 2014-03-01, v2.2 on 2015-12-31. GPS data end in 2013."""
    assert load_config()["backtest"]["test_years"][0] > 2015


def uniform(exx: float, eyy: float, exy: float, lat0=-10, lat1=10, lon0=-10, lon1=10) -> pd.DataFrame:
    la, lo = np.meshgrid(np.arange(lat0 + .1, lat1, .2), np.arange(lon0 + .125, lon1, .25), indexing="ij")
    mid, rad = (exx + eyy) / 2, np.hypot((exx - eyy) / 2, exy)
    return pd.DataFrame({"lat": la.ravel(), "lon": lo.ravel(), "exx": exx, "eyy": eyy, "exy": exy, "sd_exx": 1.0, "sd_eyy": 1.0, "sd_exy": 1.0,
                         "e1": mid + rad, "e2": mid - rad})


def test_strain_features_on_a_uniform_field():
    g = Grid(2.0)
    f = strain_features(uniform(30.0, -40.0, 0.0), g)
    i, far = g.index([1.0], [1.0])[0], g.index([51.0], [101.0])[0]
    assert f["gs_cover"][i] == pytest.approx(1, abs=1e-3)
    assert f["gs_mean"][i] == pytest.approx(50)
    assert f["gs_total"][i] == pytest.approx(40 * g.area_km2[i] / 1e4, rel=1e-3)
    assert f["gs_snr"][i] == pytest.approx(25)
    # Rigid by assumption is recorded as missing, never as a measured zero.
    assert f["gs_cover"][far] == 0 and np.isnan(f.loc[far, ["gs_mean", "gs_style", "gs_snr"]].to_numpy(float)).all()


@pytest.mark.parametrize("e,style", [((0, -10, 0), -1), ((10, 0, 0), 1), ((0, 0, 10), 0)])
def test_strain_style_sign(e, style):
    g = Grid(2.0)
    assert strain_features(uniform(*map(float, e)), g)["gs_style"][g.index([1.0], [1.0])[0]] == pytest.approx(style, abs=1e-6)


def test_strain_at_the_date_line():
    g = Grid(2.0)
    f = strain_features(uniform(10.0, 0.0, 0.0, lon0=178, lon1=182), g)
    assert f["gs_cover"][g.index([1.0], [179.0])[0]] == pytest.approx(f["gs_cover"][g.index([1.0], [-179.0])[0]], abs=1e-3)


def test_real_strain_has_known_signs_and_magnitudes():
    g = Grid(2.0)
    f = strain_features(load_gsrm(), g)
    at = lambda la, lo: f.loc[g.index([la], [lo])[0]]
    assert at(28, 85)["gs_style"] < -0.5 and at(0, -25)["gs_style"] > 0.5 and abs(at(36, -120.5)["gs_style"]) < 0.4
    assert at(39, -98)["gs_cover"] == 0 and at(36, -120.5)["gs_mean"] > 50
    assert list(f.columns) == STRAIN


def test_ndk_parsing():
    d = parse_ndk(NDK).iloc[0]
    assert (d["latitude"], d["longitude"], d["depth"]) == (-29.25, -176.96, 47.8)
    assert d["mag"] == pytest.approx(2 / 3 * (np.log10(9.56e26) - 16.1), abs=0.006)
    assert d["time"] == pd.Timestamp("1976-01-01 01:29:53.4", tz="UTC")


def test_known_large_events():
    for cat in (load_gcmt(), load_iscgem()):
        assert cat[cat["time"].dt.strftime("%Y-%m-%d") == "2011-03-11"]["mag"].max() == pytest.approx(9.1, abs=0.05)


def events(rows):
    return pd.DataFrame([{"time": pd.Timestamp("2000-01-01", tz="UTC") + pd.Timedelta(seconds=t), "latitude": la, "longitude": lo} for t, la, lo in rows])


def test_match_is_one_to_one_and_prefers_the_closest():
    a = events([(0, 0, 0), (20, 0, 0), (500, 0, 0), (1000, 0, 179.9)])
    b = events([(19, 0.1, 0), (2, 0.1, 0), (500, 10, 0), (1001, 0, -179.9)])
    assert match(a, b).tolist() == [1, 0, -1, 3]


def test_rounding_like_comcat():
    assert round1(pd.Series([5.45, 5.449, 5.55, 6.0])).tolist() == [5.5, 5.4, 5.6, 6.0]


def test_harmonised_threshold_only_uses_measured_mw():
    h = harmonised()
    assert h["mw_known"][h["mag"] >= 5.5].all()
    assert h["id"].is_unique and h["time"].dt.year.min() == 1977


def test_versions_are_read_as_of_a_date():
    from src.phase2.vintage import as_of
    t = lambda s: pd.Timestamp(s, tz="UTC")
    row = lambda e, when, mag, status="UPDATE", code="a", w=1: {"event": e, "source": "us", "code": code, "published": t(when), "status": status,
                                                              "weight": w, "mag": mag, "latitude": 1.0, "longitude": 1.0}
    v = pd.DataFrame([row("x", "2019-12-30", 5.7), row("x", "2020-02-01", 5.4), row("y", "2020-01-05", 6.0), row("z", "2019-12-01", 5.6),
                      row("z", "2019-12-20", np.nan, "DELETE"), row("z", "2019-12-10", 5.5, code="b", w=0)])
    a = as_of(v, pd.Series(t("2020-01-01"), index=["x", "y", "z"]))
    assert a["mag"].to_dict() == {"x": 5.7, "z": 5.5}  # y not published yet, z falls back to another author


def test_a_forecast_cannot_be_late_or_replaced(tmp_path):
    from datetime import datetime, timezone
    from src.phase2.prospective import check_can_issue, score
    with pytest.raises(SystemExit):
        check_can_issue(2027, tmp_path / "new", datetime(2027, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(SystemExit):
        check_can_issue(2027, tmp_path, datetime(2026, 12, 26, tzinfo=timezone.utc))
    check_can_issue(2027, tmp_path / "new", datetime(2026, 12, 26, tzinfo=timezone.utc))
    with pytest.raises(SystemExit):
        score(2027, datetime(2028, 1, 15, tzinfo=timezone.utc))


def test_issued_forecasts_match_their_records(tmp_path):
    from src.phase2.prospective import verify
    verify()
    (tmp_path / "2030").mkdir()
    for name in ("forecast.csv", "models.joblib"):
        (tmp_path / "2030" / name).write_text("x")
    (tmp_path / "2030" / "record.json").write_text(json.dumps({"sha256": {"forecast.csv": "0", "models.joblib": "0"}}))
    with pytest.raises(RuntimeError):
        verify(tmp_path)
