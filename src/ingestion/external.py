"""Independent static data: PB2002 plate boundaries and the published GEAR1 forecast.

PB2002 (Bird, 2003) predates every test year. GEAR1 (Bird et al., 2015) was frozen before
its prospective test began in October 2015, so it is an honest benchmark for 2018 onward.
GEAR1 is a 4.7 GB file on a slow host, so one longitude column in twenty is read (about 0.25 GB)
and only a 0.5 x 2 degree map is stored.

    python -m src.ingestion.external
"""
from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import requests

from src.common import EXTERNAL, get_logger

log = get_logger("external")
PB_URL = "https://raw.githubusercontent.com/fraxen/tectonicplates/master/GeoJSON/PB2002_steps.json"
PB_STEPS = 5824  # 5819 in the paper; the mirror splits steps at the date line
GEAR_URL = "https://zenodo.org/api/records/7086053/files/GEAR1.dat/content"
GEAR_BYTES = 4_690_445_703


def fetch_pb2002() -> None:
    """Store the boundary steps as CSV. The author's own server truncates downloads, hence the mirror."""
    out = EXTERNAL / "pb2002_steps.csv"
    if not out.exists():
        r = requests.get(PB_URL, timeout=90)
        r.raise_for_status()
        rows = []
        for f in r.json()["features"]:
            p = f["properties"]
            rows.append((p["STARTLONG"], p["STARTLAT"], p["FINALLONG"], p["FINALLAT"], p["STEPLENGTH"],
                         p["VELOCITYLE"], p["STEPCLASS"]))
        if len(rows) != PB_STEPS:
            raise RuntimeError(f"PB2002: expected {PB_STEPS} steps, got {len(rows)}")
        pd.DataFrame(rows, columns=["lon1", "lat1", "lon2", "lat2", "length_km", "speed", "cls"]).to_csv(out, index=False)
    log.info("PB2002 ready: %d boundary steps", len(load_pb2002()))


def load_pb2002() -> pd.DataFrame:
    """Boundary steps: end points, length, relative plate speed (mm/yr), class (SUB, OSR, ...)."""
    return pd.read_csv(EXTERNAL / "pb2002_steps.csv")


def _gear_column(col: int, session: requests.Session) -> np.ndarray:
    """Read 0.1-degree longitude column `col` (the file runs south to north, then west to east).

    Returns rates of the 360 half-degree latitude bands, scaled up to a full 2-degree-wide strip.
    """
    per_col = GEAR_BYTES / 3600
    lo = int(col * per_col)
    hi = min(int(lo + per_col), GEAR_BYTES - 1)
    for attempt in range(12):
        try:
            r = session.get(GEAR_URL, headers={"Range": f"bytes={lo}-{hi}"}, timeout=240)
            r.raise_for_status()
            if len(r.content) == hi - lo + 1:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    else:
        raise RuntimeError(f"GEAR1 column {col}: download failed")
    body = r.content[r.content.index(b"\n") + 1: r.content.rindex(b"\n") + 1]  # whole lines only
    df = pd.read_csv(io.BytesIO(body), header=None, usecols=[0, 1, 2], names=["lon", "lat", "rate"])
    # Line length varies slightly, so a range can include a little of a neighbouring column.
    if (df["lon"] - (-179.95 + 0.1 * col)).abs().max() > 0.45:
        raise RuntimeError(f"GEAR1 column {col}: unexpected longitude {df['lon'].min()}..{df['lon'].max()}")
    band = ((df["lat"] + 90) * 2).astype(int)
    total, n = np.bincount(band, df["rate"], 360), np.bincount(band, minlength=360)
    if (n[1:-1] == 0).any():
        raise RuntimeError(f"GEAR1 column {col}: missing latitudes")
    # Mean rate of a 0.1-degree cell times the 100 such cells in a 0.5 x 2 degree box.
    return total / np.maximum(n, 1) * 100


def fetch_gear1() -> None:
    """Systematic sample: the middle 0.1-degree longitude column of every 2-degree strip."""
    final, partial = EXTERNAL / "gear1_m595.npy", EXTERNAL / "gear1_partial.npy"
    if final.exists():
        return
    grid = np.load(partial) if partial.exists() else np.full((360, 180), np.nan)
    todo = np.flatnonzero(np.isnan(grid[180]))
    with requests.Session() as session:
        for i, j in enumerate(todo):
            grid[:, j] = _gear_column(20 * j + 9, session)
            np.save(partial, grid)
            if i % 10 == 0:
                log.info("GEAR1 column %d/%d", i, len(todo))
    np.save(final, grid)
    partial.unlink(missing_ok=True)
    log.info("GEAR1 done: %d strips", grid.shape[1])


if __name__ == "__main__":
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    fetch_pb2002()
    fetch_gear1()
