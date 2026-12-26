"""How different was the catalog on the day a forecast would have been issued?

    python -m src.phase2.vintage study      # reports/phase2/vintage_*.csv
    python -m src.phase2.vintage backtest   # Phase 1 model with features from the reconstructed catalog

ComCat keeps old versions of each event with the time they were published, so the values known on 1 January can be read back
for the events of the preceding November and December. Limits: only events that are M5.2+ today are looked up, smaller
events keep today's values, and the archive itself was reloaded in places, which makes some publication times too late.
"""
from __future__ import annotations

import io
import sys

import numpy as np
import pandas as pd

from src.common import get_logger
from src.evaluation.backtest import base_frame, rolling
from src.features.build import build_cube, build_table, get_cube
from src.ingestion.external import load_pb2002
from src.ingestion.usgs import http_get
from src.phase2.acquire import P2, RAW2, note
from src.phase2.catalogs import OUT
from src.phase2.experiments import CFG, FIRST, PRED2, YEARS, models, scores
from src.preprocessing.clean import haversine_km, load_catalog
from src.spatial.grid import Grid

log = get_logger("phase2.vintage")


def as_of(v: pd.DataFrame, when: pd.Series) -> pd.DataFrame:
    """Preferred origin of each event as published at `when` (indexed by event). Events not yet published are absent."""
    d = v[v["published"].to_numpy() <= when.reindex(v["event"]).to_numpy()]
    d = d.sort_values("published", kind="stable").groupby(["event", "source", "code"]).tail(1)
    d = d[(d["status"] != "DELETE") & d["mag"].notna() & d["latitude"].notna()]
    return d.sort_values(["weight", "published"], kind="stable").groupby("event").tail(1).set_index("event")


def issue_dates(v: pd.DataFrame) -> pd.Series:
    """1 January after each event."""
    t = v.drop_duplicates("event").set_index("event")["time"]
    return pd.to_datetime((t.dt.year + 1).astype(str) + "-01-01", utc=True)


def deleted_events() -> pd.DataFrame:
    f = P2 / "deleted_events.csv"
    if not f.exists():
        parts = [pd.read_csv(io.StringIO(http_get("query", {"includedeleted": "only", "starttime": f"{y}-11-01", "endtime": f"{y}-12-31T23:59:59",
                                                          "minmagnitude": 5.5, "format": "csv"}))) for y in range(2017, 2025)]
        pd.concat(parts)[["id", "time", "latitude", "longitude", "mag", "updated", "status"]].to_csv(f, index=False, lineterminator="\n")
        note(f, query="includedeleted=only, M5.5+, Nov-Dec 2017-2024")
    d = pd.read_csv(f, parse_dates=["time", "updated"])
    return d.assign(visible_at_issue=d["updated"] > pd.to_datetime((d["time"].dt.year + 1).astype(str) + "-01-01", utc=True))


def study() -> None:
    v, cat = pd.read_parquet(P2 / "vintage_versions.parquet"), load_catalog().set_index("id")
    now = cat.loc[v["event"].unique()]
    late = v.drop_duplicates("event").set_index("event")["late"].reindex(now.index).astype(bool)
    dates = {"at issue (1 January)": issue_dates(v)} | {f"{d} after the event": now["time"] + pd.Timedelta(d) for d in ("1D", "7D", "30D", "365D")}
    g, rows = Grid(CFG["grid"]["deg"]), []
    for label, when in dates.items():
        a = as_of(v, when).reindex(now.index)
        for part, m in (("Nov-Dec, all M5.2+", late), ("Jan-Oct, random sample", ~late)):
            x, y = a[m], now[m]
            ok = x["mag"].notna()
            x, y = x[ok], y[ok]
            d = y["mag"] - x["mag"]
            km = haversine_km(x["latitude"].to_numpy(), x["longitude"].to_numpy(), y["latitude"].to_numpy(), y["longitude"].to_numpy())
            rows.append({"catalog": label, "events": part, "n": len(m[m]), "published": ok.sum(), "mag_changed": (d.abs() > 0.049).mean(),
                         "mean_change": d.mean(), "sd_change": d.std(), "median_km_moved": np.median(km),
                         "crossed_up_5.5": ((x["mag"] < 5.45) & (y["mag"] >= 5.45)).sum(), "crossed_down_5.5": ((x["mag"] >= 5.45) & (y["mag"] < 5.45)).sum(),
                         "now_5.5+": (y["mag"] >= 5.45).sum(), "missing_5.5+": (now[m]["mag"][~ok] >= 5.45).sum(),
                         "changed_cell": (g.index(x["latitude"], x["longitude"]) != g.index(y["latitude"], y["longitude"])).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "vintage_changes.csv", index=False)
    d = deleted_events()
    log.info("\n%s\nM5.5+ records deleted later but visible at issue: %d of %d deleted", t.round(3).to_string(index=False), d["visible_at_issue"].sum(), len(d))


def vintage_catalog() -> pd.DataFrame:
    """Today's catalog with the November-December events of 2017-2024 put back to their state on the following 1 January."""
    v, cat = pd.read_parquet(P2 / "vintage_versions.parquet"), load_catalog()
    late = v[v["late"].astype(bool)]
    a = as_of(late, issue_dates(late))
    ids = pd.Index(late["event"].unique())
    cat = cat[~(cat["id"].isin(ids) & ~cat["id"].isin(a.index))].reset_index(drop=True)  # not yet published
    hit = cat["id"].isin(a.index).to_numpy()
    for c in ("mag", "latitude", "longitude"):
        cat.loc[hit, c] = a.loc[cat.loc[hit, "id"], c].to_numpy()
    cat["longitude"] = (cat["longitude"] + 180) % 360 - 180
    return cat[cat["mag"] >= CFG["catalog"]["min_magnitude"]].reset_index(drop=True)


def backtest() -> None:
    """Features from the reconstructed catalog, labels always from today's catalog."""
    cube, years = get_cube(CFG), YEARS["test"]
    old = build_cube(vintage_catalog(), Grid(CFG["grid"]["deg"]), cube.start, cube.last, 1, CFG["target_magnitude"], load_pb2002())
    names = ["hist_freq", "smooth", "p1"]
    out = None
    for tag, c in (("", cube), ("_vintage", old)):
        table = build_table(c, range(FIRST, years[-1] + 1), cube.layers["n55"])
        out = base_frame(cube, table, years) if out is None else out
        for k, p in rolling(table, {n: models()[n] for n in names}, years).items():
            out[k + tag] = p
    PRED2.mkdir(parents=True, exist_ok=True)
    s = scores(out, names + [f"{n}_vintage" for n in names], ("p1", "p1_vintage", "hist_freq_vintage"))
    s.to_csv(OUT / "vintage_backtest.csv")
    log.info("\n%s", s[["log_loss", "pr_auc", "recall@5", "igpc_vs_p1", "igpc_lo_vs_p1", "igpc_hi_vs_p1", "igpc_vs_hist_freq_vintage"]].round(4).to_string())


if __name__ == "__main__":
    {"study": study, "backtest": backtest}[sys.argv[1]]()
