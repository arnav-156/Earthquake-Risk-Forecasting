"""Compare ComCat with Global CMT and ISC-GEM, and build labels on a consistent moment-magnitude scale.

    python -m src.phase2.catalogs      # reports/phase2/catalog_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import ROOT, get_logger
from src.phase2.acquire import P2
from src.preprocessing.clean import haversine_km, load_catalog

log = get_logger("phase2.catalogs")
OUT = ROOT / "reports" / "phase2"
MAX_S, MAX_KM = 60.0, 200.0


def round1(m: pd.Series) -> np.ndarray:
    return np.floor(m.to_numpy(float) * 10 + 0.5 + 1e-6) / 10


def load_gcmt() -> pd.DataFrame:
    """ComCat gives magnitudes to one decimal, so its 5.5 includes Mw 5.45. The other catalogs give two decimals and are
    rounded here in the same way; otherwise hundreds of identical events would fall on different sides of the threshold.

    Global CMT with the hypocentre it was matched to as location; the centroid stays in cen_lat, cen_lon."""
    d = pd.read_parquet(P2 / "gcmt.parquet").rename(columns={"latitude": "cen_lat", "longitude": "cen_lon", "depth": "cen_depth",
                                                             "hypo_lat": "latitude", "hypo_lon": "longitude", "hypo_depth": "depth"})
    return d.assign(magType="mwc", mag2=d["mag"], mag=round1(d["mag"]))


def load_iscgem() -> pd.DataFrame:
    d = pd.read_parquet(P2 / "iscgem.parquet")
    return d.assign(mag2=d["mag"], mag=round1(d["mag"]))


def match(a: pd.DataFrame, b: pd.DataFrame, max_s: float = MAX_S, max_km: float = MAX_KM) -> np.ndarray:
    """For each row of `a`, the row number of its partner in `b`, or -1. Pairs are one to one.

    Candidates lie within both limits. The closest pair is accepted first, where closeness is the time gap and the distance,
    each as a share of its limit; magnitude is deliberately not used, because magnitude differences are what we measure.
    """
    ta, tb = (d["time"].dt.tz_convert(None).to_numpy("datetime64[ms]").astype(np.int64) / 1000 for d in (a, b))
    order = np.argsort(tb, kind="stable")
    lo, hi = np.searchsorted(tb[order], [ta - max_s, ta + max_s])
    n = hi - lo
    i = np.repeat(np.arange(len(a)), n)
    j = order[np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())]
    km = haversine_km(a["latitude"].to_numpy()[i], a["longitude"].to_numpy()[i], b["latitude"].to_numpy()[j], b["longitude"].to_numpy()[j])
    cost = np.hypot((ta[i] - tb[j]) / max_s, km / max_km)
    cost[km > max_km] = np.inf
    out, used = np.full(len(a), -1), np.zeros(len(b), bool)
    for k in np.argsort(cost, kind="stable"):
        if not np.isfinite(cost[k]):
            break
        if out[i[k]] < 0 and not used[j[k]]:
            out[i[k]], used[j[k]] = j[k], True
    return out


def harmonised(first: int = 1977) -> pd.DataFrame:
    """ComCat events with Global CMT magnitudes where a partner exists, from 1977 (GCMT is incomplete in 1976).

    Events at or above 5.5 without a GCMT partner are kept but capped at 5.4: GCMT reports nearly all events of that size,
    so the missing solution says that Mw was probably lower. `mw_known` marks measured values. GCMT events that ComCat
    lacks are not added; they are counted in the comparison table.
    """
    c, g = load_catalog(), load_gcmt()
    c = c[(c["time"].dt.year >= first) & (c["time"] <= g["time"].max())].reset_index(drop=True)
    m = match(c, g)
    mw = np.where(m >= 0, g["mag"].to_numpy()[m], np.nan)
    mag = np.where(m >= 0, mw, np.minimum(c["mag"], 5.4))
    return c.assign(mag_comcat=c["mag"], mag=mag, mw_known=m >= 0)


def compare_catalogs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = load_catalog()
    rows, diffs = [], []
    for name, o in (("GCMT", load_gcmt()), ("ISC-GEM", load_iscgem())):
        lo, hi = max(c["time"].min(), o["time"].min()), min(c["time"].max(), o["time"].max())
        a, b = (d[(d["time"] >= lo) & (d["time"] <= hi)].reset_index(drop=True) for d in (c, o))
        m = match(a, b)
        rev = np.full(len(b), -1)
        rev[m[m >= 0]] = np.flatnonzero(m >= 0)
        a["other"] = np.where(m >= 0, b["mag"].to_numpy()[m], np.nan)
        a["other2"] = np.where(m >= 0, b["mag2"].to_numpy()[m], np.nan)
        b["other"] = np.where(rev >= 0, a["mag"].to_numpy()[rev], np.nan)
        a["scale"] = a["magType"].str.lower().str[:2].map({"mw": "Mw", "mb": "mb", "ms": "Ms"}).fillna("other")
        era = lambda t: pd.cut(t.dt.year, [1972, 1980, 1990, 2000, 2010, 2017, 2026], labels=["1973-80", "1981-90", "1991-2000", "2001-10", "2011-17", "2018-26"])
        ea, eb = era(a["time"]), era(b["time"])
        for e in ea.cat.categories:
            x, y = a[ea == e], b[eb == e]
            if not len(y):
                continue
            big, bigo = x["mag"] >= 5.5, y["mag"] >= 5.5
            rows.append({"other": name, "era": e, "comcat_M5.5+": big.sum(), "other_M5.5+": bigo.sum(),
                         "comcat_only": (big & x["other"].isna()).sum(), "other_only": (bigo & y["other"].isna()).sum(),
                         "both_5.5+": (big & (x["other"] >= 5.5)).sum(), "matched_drop_below": (big & (x["other"] < 5.5)).sum(),
                         "matched_rise_above": ((x["mag"] < 5.5) & (x["other"] >= 5.5)).sum()})
            for s, z in x[x["other"].notna() & (np.maximum(x["mag"], x["other"]) >= 5.0)].groupby("scale"):
                d = z["other2"] - z["mag"]
                diffs.append({"other": name, "era": e, "comcat_scale": s, "n": len(z), "mean_diff": d.mean(), "sd_diff": d.std(),
                              "share_abs_over_0.2": (d.abs() > 0.2).mean()})
    t = pd.DataFrame(rows)
    t["agreement"] = t["both_5.5+"] / (t["comcat_M5.5+"] + t["other_M5.5+"] - t["both_5.5+"])
    t.to_csv(OUT / "catalog_match.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "catalog_magnitude_difference.csv", index=False)
    # Yearly counts show changes in coverage; the b-value-free check is the share of years below half the median.
    y = pd.DataFrame({n: d[d["mag"] >= m].groupby(d["time"].dt.year).size() for n, d, m in
                      (("comcat_5.5", c, 5.5), ("gcmt_5.5", load_gcmt(), 5.5), ("iscgem_5.5", load_iscgem(), 5.5),
                       ("iscgem_6.5", load_iscgem(), 6.5), ("iscgem_7.0", load_iscgem(), 7.0))})
    y.to_csv(OUT / "catalog_yearly_counts.csv", index_label="year")
    log.info("\n%s", t.to_string(index=False))


if __name__ == "__main__":
    compare_catalogs()
