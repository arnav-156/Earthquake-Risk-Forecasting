"""Validate the raw catalog. Every rejected row is written out with its reason.

    python -m src.preprocessing.clean
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import PROCESSED, RAW, get_logger, load_config

log = get_logger("clean")
EARTH_KM = 6371.0
KEEP = ["id", "time", "latitude", "longitude", "depth", "mag", "magType", "net", "status", "updated", "place"]


def load_raw(raw: Path = RAW) -> pd.DataFrame:
    files = sorted(raw.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no raw files in {raw}; run python -m src.ingestion.usgs")
    with ThreadPoolExecutor(8) as pool:
        return pd.concat(pool.map(pd.read_csv, files), ignore_index=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    la1, la2 = np.radians(lat1), np.radians(lat2)
    h = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin(np.radians(np.subtract(lon2, lon1)) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def clean(raw: pd.DataFrame, min_mag: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (accepted, rejected). accepted + rejected always equals the input row count."""
    df = raw.copy()
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True, errors="coerce")
    reason = pd.Series("", index=df.index)

    def reject(mask: pd.Series, why: str) -> None:
        reason[mask & (reason == "")] = why

    reject(df["id"].isna() | df["id"].duplicated(keep="first"), "missing or duplicate event id")
    reject(df["time"].isna(), "unparseable time")
    reject(~df["latitude"].between(-90, 90) | ~df["longitude"].between(-180, 180), "invalid coordinates")
    reject(~df["mag"].between(-2, 10), "invalid magnitude")
    reject(df["type"] != "earthquake", "not a tectonic earthquake")
    reject(df["mag"] < min_mag, "preferred magnitude below requested minimum")

    bad = reason != ""
    rejected = df[bad].assign(reason=reason[bad])
    ok = df.loc[~bad, KEEP].sort_values(["time", "id"]).reset_index(drop=True)
    ok["depth_missing"] = ok["depth"].isna()
    # Suspicious but kept: same place within 150 km and 30 s of the previous event. Most are
    # genuine doublets or foreshocks, so removing them would delete real earthquakes.
    gap = ok["time"].diff().dt.total_seconds()
    dist = haversine_km(ok["latitude"].shift(), ok["longitude"].shift(), ok["latitude"], ok["longitude"])
    ok["near_duplicate_flag"] = (gap <= 30) & (dist <= 150)
    return ok, rejected


def decluster(df: pd.DataFrame) -> np.ndarray:
    """Gardner-Knopoff (1974) windows, largest event first. True = mainshock.

    Used only for robustness checks. Removes fore- and aftershocks inside each window.
    """
    m = df["mag"].to_numpy()
    t = df["time"].dt.tz_convert(None).to_numpy("datetime64[s]").astype(np.int64) / 86400.0
    lat, lon = df["latitude"].to_numpy(), df["longitude"].to_numpy()
    radius = 10 ** (0.1238 * m + 0.983)
    days = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    main = np.ones(len(df), bool)
    for i in np.argsort(-m, kind="stable"):
        if not main[i]:
            continue
        lo, hi = np.searchsorted(t, [t[i] - days[i], t[i] + days[i]])
        near = np.arange(lo, hi)
        near = near[haversine_km(lat[i], lon[i], lat[near], lon[near]) <= radius[i]]
        main[near] = False
        main[i] = True
    return main


def load_catalog() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "catalog.parquet")


if __name__ == "__main__":
    cfg = load_config()
    ok, rejected = clean(load_raw(), cfg["catalog"]["min_magnitude"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ok.to_parquet(PROCESSED / "catalog.parquet", index=False)
    rejected.to_csv(PROCESSED / "rejected_events.csv", index=False)
    log.info("accepted %d, rejected %d", len(ok), len(rejected))
    for why, n in rejected["reason"].value_counts().items():
        log.info("  %s: %d", why, n)
