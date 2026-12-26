"""Write frontend/data/data.js from saved forecasts, the catalog and the evaluation tables.

    python -m src.visualization.export
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import requests

from src.common import EXTERNAL, PROCESSED, RESULTS, ROOT, get_logger, load_config
from src.evaluation.backtest import PRED
from src.preprocessing.clean import load_catalog
from src.spatial.grid import Grid

log = get_logger("export")
LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
LABELS = {"hist_freq": "History only", "smooth55_adapt": "Smoothed history", "logreg": "Logistic regression", "hgb": "Boosted trees",
          "gear1": "GEAR1"}


def land_rings() -> list[list[int]]:
    """Natural Earth 1:110m country outlines (public domain) as flat [lon, lat, ...] in tenths of a degree."""
    path = EXTERNAL / "countries_110m.geojson"
    if not path.exists():
        r = requests.get(LAND_URL, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    rings = []
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        g = f["geometry"]
        for poly in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            rings += [[round(v * 10) for pt in ring for v in pt[:2]] for ring in poly]
    return rings


def build() -> dict:
    cfg = load_config()
    grid, final, tmin = Grid(cfg["grid"]["deg"], cfg["grid"]["equal_area"]), cfg["final_model"], cfg["target_magnitude"]
    if grid.equal_area:
        raise ValueError("the globe page draws uniform latitude-longitude cells only")
    cat = load_catalog()
    ev = cat[cat["mag"] >= tmin]
    year = ev["time"].dt.year.to_numpy()
    first, last = int(year.min()), int(year.max())

    past = pd.concat([pd.read_parquet(PRED / f"ref__{final}.parquet")[["cell", "year", final]].merge(
        pd.read_parquet(PRED / "ref__hist_freq.parquet")[["cell", "year", "hist_freq"]], on=["cell", "year"]),
        pd.read_parquet(RESULTS / "lockbox_predictions.parquet")[["cell", "year", final, "hist_freq"]]])
    past = past[past["year"] >= cfg["backtest"]["test_years"][0]]
    fc = pd.read_csv(PROCESSED / "forecast.csv")
    q = lambda v: np.round(np.asarray(v) * 1e4).astype(int).tolist()  # noqa: E731
    p = {int(y): q(g.sort_values("cell")[final]) for y, g in past.groupby("year")}
    base = {int(y): q(g.sort_values("cell")["hist_freq"]) for y, g in past.groupby("year")}
    nxt = int(fc["year"].iloc[0])
    p[nxt], base[nxt] = q(fc["probability"]), q(fc["history_only"])

    cell = grid.index(ev["latitude"], ev["longitude"])
    hist: dict[int, list[list[int]]] = {}
    for (c, y), n in pd.Series(1, index=[cell, year]).groupby(level=[0, 1]).sum().items():
        hist.setdefault(int(c), []).append([int(y) - first, int(n)])
    # Label a cell by the country or region in the USGS description of its latest event.
    names = ev["place"].fillna("").str.split(",").str[-1].str.replace(r"^\d+ km \w+ of ", "", regex=True).str.strip()
    places = {int(c): n for c, n in zip(cell, names) if n}

    s = pd.read_csv(RESULTS / "test_scores.csv").set_index("model")
    rows = [["Final model" if m == final else LABELS.get(m, m), f"{s.loc[m, 'recall@5']:.0%}", f"{s.loc[m, 'precision@5']:.0%}", f"{s.loc[m, 'pr_auc']:.2f}"]
            for m in dict.fromkeys(["hist_freq", "smooth55_adapt", "logreg", "hgb", final])]
    a, b = cfg["backtest"]["test_years"]
    return {
        "deg": grid.deg, "minMag": tmin, "years": sorted(p), "firstYear": first, "lastYear": last,
        "catalogEnd": f"{cat['time'].max():%d %B %Y}", "p": p, "base": base, "lo": q(fc["fit_p05"]), "hi": q(fc["fit_p95"]),
        "hist": hist, "places": places, "land": land_rings(),
        "events": [[int(y), round(la, 2), round(lo, 2), round(m, 1)] for y, la, lo, m in zip(year, ev["latitude"], ev["longitude"], ev["mag"])],
        "verdict": (RESULTS / "verdict.txt").read_text(encoding="utf-8").strip(),
        "scores": {"head": ["Method", "Found", "Hit rate", "PR AUC"], "rows": rows,
                   "note": f"Mean over {a}-{b}, each year forecast without later data. Found: share of active cells inside the top 5% of cells. "
                           "Hit rate: share of those top cells that were active."},
    }


if __name__ == "__main__":
    out = ROOT / "frontend" / "data" / "data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.DATA=" + json.dumps(build(), separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
    log.info("wrote %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
