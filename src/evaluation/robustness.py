"""Attempts to break the headline result. Each study writes one CSV to reports/results/.

    python -m src.evaluation.robustness original_split ablation grid ...
"""
from __future__ import annotations

import sys
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.common import RESULTS, get_logger, load_config
from src.evaluation.backtest import base_frame, load_predictions, rolling
from src.evaluation.metrics import compare, log_lik, score_table, top_weights
from src.features.build import BRIEF, FEATURES, GROUPS, Cube, build_table, compute_features, gear1_rate, get_cube, window_index
from src.features.warm import VARIANTS
from src.models.zoo import Linear, LogRate, hgb, thin, zoo
from src.preprocessing.clean import decluster, load_catalog
from src.spatial.grid import counts_by_window

log = get_logger("robustness")
CFG = load_config()
FIRST = CFG["backtest"]["first_target"]
TEST = list(range(CFG["backtest"]["test_years"][0], CFG["backtest"]["test_years"][1] + 1))
SEED = CFG["seed"]
SIMPLE, SMOOTH, FINAL = "hist_freq", "smooth55_adapt", CFG["final_model"]
SHOW = ["precision@1", "recall@1", "precision@5", "recall@5", "event_cov@5", "area_recall@5", "pr_auc", "roc_auc",
        "area_skill", "brier", "log_loss", "forecast_over_observed"]


def summary(pred: pd.DataFrame, models: list[str], **tags: object) -> pd.DataFrame:
    s = score_table(pred, models).groupby("model")[SHOW].mean().reindex(models).reset_index()
    for k, v in reversed(tags.items()):
        s.insert(0, k, v)
    return s


def forecast(cube: Cube, table: pd.DataFrame, names: list[str], frozen: tuple[int, int] | None = None,
             years: list[int] = TEST) -> pd.DataFrame:
    z = zoo(SEED)
    out = base_frame(cube, table, years)
    for k, v in rolling(table, {n: z[n] for n in names}, years, frozen).items():
        out[k] = v
    return out


def original_split() -> pd.DataFrame:
    """The brief's design: history from 1990, train 2000-2014, test 2018-2025, then one change at a time."""
    names = [SIMPLE, "hgb_default", FINAL]
    rows = []
    cube = get_cube(load_config(catalog__history_start=1990))
    table = build_table(cube, range(2000, TEST[-1] + 1))
    for label, frozen in (("A: train 2000-2014, features refreshed yearly", (2000, 2014)),
                          ("B: train 2000-2017, features refreshed yearly", (2000, 2017)),
                          ("C: rolling origin, train 2000 to T-1", None)):
        rows.append(summary(forecast(cube, table, names, frozen), names, design=label))
    # Nothing after 2014 is used at all: neither labels nor features.
    stale = table[table["year"] <= 2014]
    f = compute_features(cube.past(2015), cube.static)
    for y in TEST:
        d = table[table["year"] == y].copy()
        d[f.columns] = f.to_numpy()
        stale = pd.concat([stale, d])
    rows.append(summary(forecast(cube, stale, names, (2000, 2014)), names,
                        design="D: as A, features also frozen at end of 2014"))
    full = get_cube(CFG)
    t = build_table(full, range(FIRST, TEST[-1] + 1))
    rows.append(summary(forecast(full, t, names), names, design="E: rolling origin, history from 1973"))
    return pd.concat(rows)


def ablation() -> pd.DataFrame:
    """One fit on years up to 2017 per variant; the test years are predicted with refreshed features."""
    cube = get_cube(CFG)
    table = build_table(cube, range(FIRST, TEST[-1] + 1))
    out = base_frame(cube, table, TEST)
    variants = {"all features": FEATURES, "brief features": BRIEF}
    variants |= {f"without {g}": [f for f in FEATURES if f not in c] for g, c in GROUPS.items()}
    own = GROUPS["own_long"] + GROUPS["own_recent"]
    spatial = GROUPS["spatial_long"] + GROUPS["spatial_recent"]
    small = GROUPS["small_mag"] + GROUPS["small_mag_recent"]
    recent = GROUPS["own_recent"] + GROUPS["spatial_recent"] + GROUPS["small_mag_recent"] + ["accel", "recent_vs_long", "r250_m65_roll5", "maxmag_250_5y"]
    variants |= {"own cell only": own, "own cell + spatial": own + spatial, "own cell + spatial + small events": own + spatial + small,
                 "without any recency feature": [f for f in FEATURES if f not in recent and not f.startswith("yrs")],
                 "without any neighbour or kernel": [f for f in FEATURES if f in own + ["rate_m5", "rate_m45", "yrs_since_m55"] + GROUPS["tectonic"][:3] + GROUPS["geometry"]]}
    make = {}
    for name, cols in variants.items():
        make[f"logreg | {name}"] = lambda c=cols: Linear(c)
        make[f"hgb | {name}"] = lambda c=cols: hgb(SEED, c)
    for k, v in rolling(table, make, TEST, (FIRST, TEST[0] - 1)).items():
        out[k] = v
    rows = []
    for name in make:
        kind = name.split(" | ")[0]
        c = compare(out, name, f"{kind} | all features", 1000)
        rows.append({"model": kind, "variant": name.split(" | ")[1], "n_features": len(variants[name.split(" | ")[1]]),
                     **summary(out, [name]).iloc[0][["recall@5", "pr_auc", "log_loss"]],
                     **{f"d_{k}": c[k] for k in ("igpc", "igpc_lo", "igpc_hi", "recall@5", "recall@5_lo", "recall@5_hi")}})
    return pd.DataFrame(rows)


def grid() -> pd.DataFrame:
    """Same pipeline on other grids, another year boundary and shorter history."""
    rows = []
    names = [SIMPLE, SMOOTH, FINAL]
    for name, (over, last) in VARIANTS.items():
        cfg = load_config(**over)
        cube = get_cube(cfg, last)
        first = max(FIRST, cube.start + 10)
        if name == "deg1":
            first = 2000  # 64,800 cells per year; keeps memory within a laptop's reach
        table = build_table(cube, range(first, TEST[-1] + 1))
        out = forecast(cube, table, names, (first, TEST[0] - 1))
        s = summary(out, names, variant=name, cells=cube.grid.n, active_per_year=out["y"].sum() / len(TEST))
        c = {m: compare(out, m, SIMPLE, 1000) for m in names[1:]} | {SIMPLE: {}}
        c2 = compare(out, FINAL, SMOOTH, 1000)
        s["igpc_vs_simple"] = [c[m].get("igpc", 0.0) for m in names]
        s["igpc_vs_smooth"] = [np.nan, 0.0, c2["igpc"]]
        s["igpc_vs_smooth_lo"], s["igpc_vs_smooth_hi"] = [np.nan, 0, c2["igpc_lo"]], [np.nan, 0, c2["igpc_hi"]]
        s["d_recall@5_vs_smooth"] = [np.nan, 0.0, c2["recall@5"]]
        s["d_recall@5_lo"], s["d_recall@5_hi"] = [np.nan, 0, c2["recall@5_lo"]], [np.nan, 0, c2["recall@5_hi"]]
        rows.append(s)
        log.info("grid %s done", name)
    return pd.concat(rows)


def mainshocks() -> pd.DataFrame:
    """Retrain and score against declustered labels: is skill only aftershock persistence?"""
    cube, cat = get_cube(CFG), load_catalog()
    cat = cat[cat["mag"] >= CFG["target_magnitude"]].reset_index(drop=True)
    main = decluster(cat)
    log.info("mainshocks: %d of %d", main.sum(), len(cat))
    c = cat[main]
    lab = counts_by_window(cube.grid.index(c["latitude"], c["longitude"]), window_index(c["time"], 1) - cube.start,
                           cube.grid.n, cube.last - cube.start + 1)
    names, rows = [SIMPLE, "recent5", SMOOTH, FINAL], []
    for label, arr in (("all events", None), ("mainshocks only", lab)):
        table = build_table(cube, range(FIRST, TEST[-1] + 1), arr)
        out = forecast(cube, table, names, (FIRST, TEST[0] - 1))
        s = summary(out, names, target=label, active_cell_years=out["y"].sum())
        for ref in (SIMPLE, SMOOTH):
            s[f"igpc_vs_{ref}"] = [0.0 if m == ref else compare(out, m, ref, 1000)["igpc"] for m in names]
        k = compare(out, FINAL, SMOOTH, 1000)
        s["final_igpc_lo"], s["final_igpc_hi"] = k["igpc_lo"], k["igpc_hi"]
        rows.append(s)
    return pd.concat(rows)


def placebo() -> pd.DataFrame:
    """Shuffle the order of history years. Long-term rates survive, recency and trends become noise."""
    cube = get_cube(CFG)
    names, rows = [SIMPLE, FINAL], []
    real = build_table(cube, range(FIRST, TEST[-1] + 1))
    out = forecast(cube, real, names, (FIRST, TEST[0] - 1))
    for rep in range(3):
        rng, frames = np.random.default_rng(SEED + rep), []
        for t in range(FIRST, TEST[-1] + 1):
            past = cube.past(t)
            order = rng.permutation(t - cube.start)
            shuffled = {k: v[:, order] for k, v in past.items()}
            within = past["last55"] - np.arange(t - cube.start)  # keep the time inside the year
            shuffled["last55"] = within[:, order] + np.arange(t - cube.start)
            f = compute_features(shuffled, cube.static)
            base = real.loc[real["year"] == t, ["cell", "year", "count", "y"]].reset_index(drop=True)
            frames.append(pd.concat([base, f], axis=1))
        o = forecast(cube, pd.concat(frames, ignore_index=True), [FINAL], (FIRST, TEST[0] - 1))
        out[f"shuffled_{rep}"] = o[FINAL]
        c = compare(out, FINAL, f"shuffled_{rep}", 1000)
        rows.append({"replicate": rep, **c})
    s = summary(out, [SIMPLE, FINAL] + [f"shuffled_{r}" for r in range(3)])
    s.to_csv(RESULTS / "placebo_scores.csv", index=False)
    return pd.DataFrame(rows)


def spatial_blocks() -> pd.DataFrame:
    """Hold out whole 30-degree blocks: train elsewhere, predict cells whose region was never trained on."""
    cube = get_cube(CFG)
    table = build_table(cube, range(FIRST, TEST[-1] + 1))
    block = (cube.grid.lat // 30).astype(int) * 12 + (cube.grid.lon // 30).astype(int)
    fold = np.random.default_rng(SEED).permutation(200)[block - block.min()] % 5
    names = [SIMPLE, SMOOTH, "logreg", "hgb", FINAL]
    names = list(dict.fromkeys(names))
    normal = forecast(cube, table, names, (FIRST, TEST[0] - 1))
    held = base_frame(cube, table, TEST)
    z, yr, tf = zoo(SEED), table["year"].to_numpy(), fold[table["cell"]]
    test_fold = fold[held["cell"]]
    for n in names:
        held[n] = 0.0
        for k in range(5):
            m = z[n]().fit(*thin(table[(yr < TEST[0]) & (tf != k)]))
            held.loc[test_fold == k, n] = m.predict(table[(yr >= TEST[0]) & (tf == k)])
    a, b = summary(normal, names, training="all regions"), summary(held, names, training="region held out")
    for d, s in ((normal, a), (held, b)):
        s["igpc_vs_simple"] = [0.0 if n == SIMPLE else compare(d, n, SIMPLE, 200)["igpc"] for n in names]
        s["igpc_vs_smooth"] = [0.0 if n == SMOOTH else compare(d, n, SMOOTH, 200)["igpc"] for n in names]
    return pd.concat([a, b])


REGIONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "Japan-Kuril-Kamchatka": lambda la, lo: (la >= 28) & (la < 62) & (lo >= 128) & (lo < 170),
    "Aleutians-Alaska": lambda la, lo: (la >= 48) & (la < 68) & ((lo >= 170) | (lo < -140)),
    "Philippines-Indonesia-PNG": lambda la, lo: (la >= -13) & (la < 28) & (lo >= 92) & (lo < 156),
    "SW Pacific (Solomon-Vanuatu-Tonga-NZ)": lambda la, lo: (la >= -50) & (la < 0) & ((lo >= 156) | (lo < -170)),
    "Latin America": lambda la, lo: (la >= -58) & (la < 24) & (lo >= -110) & (lo < -58),
    "North America west": lambda la, lo: (la >= 24) & (la < 60) & (lo >= -140) & (lo < -105),
    "Mediterranean-Middle East": lambda la, lo: (la >= 24) & (la < 48) & (lo >= -12) & (lo < 64),
    "Central and South Asia": lambda la, lo: (la >= 13) & (la < 56) & (lo >= 64) & (lo < 110),
}


def slices() -> pd.DataFrame:
    """Selections are global (top 5% of all cells); each row reports the outcome inside one slice."""
    p, _ = load_predictions()
    p = p[p["year"].isin(TEST)].reset_index(drop=True)
    cube, cat = get_cube(CFG), load_catalog()
    names = [SIMPLE, SMOOTH, FINAL]
    sel = {n: np.concatenate([top_weights(g[n].to_numpy(), 0.05) for _, g in p.groupby("year")]) for n in names}
    y = p["y"].to_numpy(float)
    ll = {n: log_lik(y, p[n]) for n in names}
    reg = np.full(len(p), "Ridges, oceans and stable interiors", dtype=object)
    for r, f in reversed(REGIONS.items()):
        reg[f(p["lat"].to_numpy(), p["lon"].to_numpy())] = r
    prior = np.concatenate([(cube.past(t)["n55"].sum(1)) for t in TEST])
    prior5 = np.concatenate([(cube.past(t)["n5"].sum(1)) for t in TEST])
    history = np.select([prior == 0, prior <= 2, prior <= 10], ["no earlier M5.5+ in cell", "1-2 earlier", "3-10 earlier"], "over 10 earlier")
    groups = {"region": reg, "history of cell": history,
              "novel cell": np.where(prior > 0, "seen before", np.where(prior5 > 0, "new M5.5+, had M5.0+", "new M5.5+, never M5.0+")),
              "year": p["year"].astype(str).to_numpy()}
    rows = []
    for kind, lab in groups.items():
        for v in pd.unique(lab):
            m = lab == v
            pos = y[m].sum()
            rows.append({"slice": kind, "value": v, "cell_years": m.sum(), "active": pos,
                         **{f"recall@5 {n}": (sel[n][m] * y[m]).sum() / max(pos, 1) for n in names},
                         f"igpc {FINAL} vs {SMOOTH}": (ll[FINAL][m] - ll[SMOOTH][m]).sum() / max(pos, 1),
                         f"igpc {FINAL} vs {SIMPLE}": (ll[FINAL][m] - ll[SIMPLE][m]).sum() / max(pos, 1)})
    # Magnitude classes are event-level coverage, not cell-year recall.
    e = cat[(cat["mag"] >= 5.5) & cat["time"].dt.year.isin(TEST)]
    pos = (e["time"].dt.year.to_numpy() - TEST[0]) * cube.grid.n + cube.grid.index(e["latitude"], e["longitude"])
    for lo, hi in ((5.5, 6.0), (6.0, 6.5), (6.5, 7.0), (7.0, 10.0)):
        k = pos[((e["mag"] >= lo) & (e["mag"] < hi)).to_numpy()]
        rows.append({"slice": "event coverage by magnitude", "value": f"M{lo}-{hi}", "active": len(k),
                     **{f"recall@5 {n}": sel[n][k].mean() for n in names}})
    return pd.DataFrame(rows)


def stability() -> pd.DataFrame:
    """Year-to-year overlap of the top 5%, dependence on the busiest cells, and the skill ceiling."""
    p, _ = load_predictions()
    p = p[p["year"].isin(TEST)].reset_index(drop=True)
    rng, rows = np.random.default_rng(SEED), []
    for n in (SIMPLE, SMOOTH, FINAL):
        g = [d for _, d in p.groupby("year")]
        w = [top_weights(d[n].to_numpy(), .05) > .5 for d in g]
        jac = np.mean([(a & b).sum() / (a | b).sum() for a, b in zip(w, w[1:])])
        busiest = p.groupby("cell")["count"].sum().nlargest(20).index
        q = p[~p["cell"].isin(busiest)]
        sim = []  # recall@5 expected if the model's own probabilities were exactly true
        for d, s in zip(g, w):
            u = rng.random((200, len(d))) < d[n].to_numpy()
            sim.append((u & s).sum(1) / u.sum(1))
        sim = np.mean(sim, axis=0)
        rows.append({"model": n, "jaccard_next_year": jac, "recall@5": score_table(p, [n])["recall@5"].mean(),
                     "recall@5 without 20 busiest cells": score_table(q, [n])["recall@5"].mean(),
                     "recall@5 if model were exactly true": sim.mean(), "sim_lo": np.quantile(sim, .025), "sim_hi": np.quantile(sim, .975)})
    return pd.DataFrame(rows)


def gear1_target() -> pd.DataFrame:
    """Compare with GEAR1 on GEAR1's own target: shallow (70 km or less) events of M5.95 and above."""
    cube, cat = get_cube(CFG), load_catalog()
    c = cat[(cat["mag"] >= 5.95) & (cat["depth"].fillna(10) <= 70)]
    lab = counts_by_window(cube.grid.index(c["latitude"], c["longitude"]), window_index(c["time"], 1) - cube.start,
                           cube.grid.n, cube.last - cube.start + 1)
    table = build_table(cube, range(FIRST, TEST[-1] + 1), lab)
    table["_gear1"] = gear1_rate(cube.grid)[table["cell"]]
    make = {n: zoo(SEED)[n] for n in (SIMPLE, SMOOTH, FINAL)} | {"gear1": lambda: LogRate("_gear1", 1e-6)}
    out = base_frame(cube, table, TEST)
    for k, v in rolling(table, make, TEST, (FIRST, TEST[0] - 1)).items():
        out[k] = v
    s = summary(out, list(make), active_cell_years=out["y"].sum())
    for k in ("igpc", "recall@5"):
        for suffix in ("", "_lo", "_hi"):
            s[f"vs_gear1_{k}{suffix}"] = [0.0 if m == "gear1" else compare(out, m, "gear1", 1000)[k + suffix] for m in make]
    return s


STUDIES = {f.__name__: f for f in (original_split, ablation, grid, mainshocks, placebo, spatial_blocks, slices, stability, gear1_target)}

if __name__ == "__main__":
    for name in sys.argv[1:] or STUDIES:
        t = time.time()
        STUDIES[name]().to_csv(RESULTS / f"{name}.csv", index=False)
        log.info("%s: %.0fs", name, time.time() - t)
