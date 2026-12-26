"""Checks around the main Phase 2 comparison. Each study writes one CSV to reports/phase2/.

    python -m src.phase2.studies seeds heldout labels history m7 mainshocks slices

Studies that refit models use one fit on years up to 2017 and predict 2018-2025 with refreshed features, as the Phase 1 ablation did.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.common import EXTERNAL, get_logger
from src.evaluation.backtest import base_frame, rolling
from src.evaluation.metrics import compare, log_lik, score_table, top_weights
from src.evaluation.robustness import REGIONS
from src.features.build import FEATURES, build_cube, get_cube, window_index
from src.ingestion.external import load_pb2002
from src.models.zoo import LogRate, thin
from src.phase2.catalogs import OUT, harmonised, load_gcmt, load_iscgem
from src.phase2.experiments import CFG, FIRST, SEED, YEARS, LinearPlus, load, make_table, models, scores
from src.preprocessing.clean import decluster, load_catalog
from src.spatial.grid import Grid, chord_to_km, counts_by_window, unit

log = get_logger("phase2.studies")
TEST = YEARS["test"]
FROZEN = (FIRST, TEST[0] - 1)
MAIN = ["hist_freq", "smooth", "p1", "p1_strain"]
SHORT = ["log_loss", "pr_auc", "recall@5"]


def labels_from(cat: pd.DataFrame, cube, mag: float = 5.5) -> np.ndarray:
    c = cat[cat["mag"] >= mag]
    w = window_index(c["time"], 1) - cube.start
    ok = (w >= 0) & (w <= cube.last - cube.start)
    return counts_by_window(cube.grid.index(c["latitude"], c["longitude"])[ok], w[ok], cube.grid.n, cube.last - cube.start + 1)


def relabel(table: pd.DataFrame, cube, lab: np.ndarray) -> pd.DataFrame:
    n = lab[table["cell"], table["year"] - cube.start]
    return table.assign(count=n, y=(n > 0).astype(np.float32))


def fit_predict(table: pd.DataFrame, cube, names: list[str], years: list[int] = TEST, seed: int = SEED) -> pd.DataFrame:
    out = base_frame(cube, table, years)
    for k, v in rolling(table, {n: models(seed)[n] for n in names}, years, FROZEN).items():
        out[k] = v
    return out


def pair(pred: pd.DataFrame, a: str, b: str, **tags: object) -> dict:
    return {**tags, "active": pred["y"].sum(), **compare(pred, a, b, 2000)}


def seeds() -> pd.DataFrame:
    """Is the difference larger than the randomness of LightGBM?"""
    cube = get_cube(CFG)
    t, rows, runs = make_table(cube, TEST[-1]), [], []
    for s in range(5):
        p = fit_predict(t, cube, ["p1", "p1_strain"], seed=s)
        runs.append(p)
        rows.append(pair(p, "p1_strain", "p1", seed=s))
    m = runs[0].copy()
    for n in ("p1", "p1_strain"):
        m[n] = np.mean([r[n] for r in runs], axis=0)
    rows.append(pair(m, "p1_strain", "p1", seed="mean of 5"))
    rows.append(pair(m.assign(one=runs[0]["p1"]), "p1", "one", seed="Phase 1: mean of 5 against 1"))
    return pd.DataFrame(rows)


def heldout() -> pd.DataFrame:
    """Train without a cell's 30-degree region (the folds of Phase 1), then predict it."""
    cube = get_cube(CFG)
    t = make_table(cube, TEST[-1])
    block = (cube.grid.lat // 30).astype(int) * 12 + (cube.grid.lon // 30).astype(int)
    fold = np.random.default_rng(SEED).permutation(200)[block - block.min()] % 5
    names, yr, tf = [*MAIN, "smooth_strain_linear"], t["year"].to_numpy(), fold[t["cell"]]
    out = base_frame(cube, t, TEST)
    of = fold[out["cell"]]
    for k in range(5):
        train = thin(t[(yr < TEST[0]) & (tf != k)])
        for n in names:
            out.loc[of == k, n] = models()[n]().fit(*train).predict(t[(yr >= TEST[0]) & (tf == k)])
    out.to_parquet(OUT / "predictions" / "heldout.parquet", index=False)
    return scores(out, names).reset_index()


def labels() -> pd.DataFrame:
    """Same ComCat features, labels from other catalogs. Also: models trained on ComCat labels, judged on the Mw labels."""
    cube = get_cube(CFG)
    base = make_table(cube, TEST[-1])
    sets = {"ComCat": None, "ComCat with GCMT Mw": harmonised(), "GCMT": load_gcmt(), "ISC-GEM": load_iscgem()}
    rows, comcat = [], None
    for name, cat in sets.items():
        t = base if cat is None else relabel(base, cube, labels_from(cat, cube))
        years = [y for y in TEST if y <= 2021] if name == "ISC-GEM" else TEST
        p = fit_predict(t, cube, MAIN, years)
        comcat = p if cat is None else comcat
        s = scores(p, MAIN, n_boot=1000).reset_index()
        rows.append(s.assign(labels=name, trained_on="same labels", active_per_year=p["y"].sum() / len(years)))
        if cat is not None:  # judge the ComCat-trained models on these labels
            q = p[["cell", "year", "y", "count", "area", "lat", "lon"]].merge(comcat[["cell", "year", *MAIN]], on=["cell", "year"])
            s = scores(q, MAIN, n_boot=1000).reset_index()
            rows.append(s.assign(labels=name, trained_on="ComCat labels", active_per_year=q["y"].sum() / len(years)))
            q["p1_same"] = p["p1"].to_numpy()
            log.info("%s: Phase 1 trained on these labels against trained on ComCat labels: %s", name, {k: round(v, 4) for k, v in compare(q, "p1_same", "p1", 1000).items() if k.startswith("igpc")})
    return pd.concat(rows)


def history() -> pd.DataFrame:
    """Does a history on a consistent Mw scale make better features? Labels are GCMT-scale in both arms, both histories start in 1977."""
    cat, lab_cat = load_catalog(), harmonised()
    g, last = Grid(CFG["grid"]["deg"]), TEST[-1]
    out, pb = None, load_pb2002()
    for tag, c in (("comcat", cat), ("mw", lab_cat)):
        cube = build_cube(c[c["time"].dt.year >= 1977], g, 1977, last, 1, 5.5, pb)
        t = make_table(cube, last, FIRST, labels_from(lab_cat, cube))
        p = fit_predict(t, cube, ["hist_freq", "smooth", "p1"])
        out = base_frame(cube, t, TEST) if out is None else out
        for n in ("hist_freq", "smooth", "p1"):
            out[f"{n}|{tag}"] = p[n]
    return pd.DataFrame([{"model": n, **compare(out, f"{n}|mw", f"{n}|comcat", 2000),
                          **{f"{m}_{tag}": score_table(out, [f"{n}|{tag}"])[m].mean() for tag in ("comcat", "mw") for m in SHORT}}
                         for n in ("hist_freq", "smooth", "p1")])


class Few:
    """Logistic regression on the logs of a few columns, for targets with few events."""

    def __init__(self, **cols: float) -> None:
        self.cols = cols

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.log(df[c].to_numpy(float) + e) for c, e in self.cols.items()])

    def fit(self, df, w=None) -> "Few":
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(C=1e6, max_iter=300, solver="newton-cholesky").fit(self._x(df), df["y"], w)
        return self

    def predict(self, df) -> np.ndarray:
        return self.m.predict_proba(self._x(df))[:, 1]


def m7() -> pd.DataFrame:
    """M7+ target with two to four fitted numbers per model; about 14 active cells per year do not support more."""
    cube = get_cube(CFG)
    base = make_table(cube, TEST[-1])
    rows = []
    for mag in (6.5, 7.0):
        t = relabel(base, cube, labels_from(load_catalog(), cube, mag))
        make = {"seismicity": lambda: Few(_ka_55=1e-4), "strain only": lambda: Few(gs_r250=0.1), "seismicity + strain": lambda: Few(_ka_55=1e-4, gs_r250=0.1),
                "seismicity + M6.5+ within 250 km": lambda: Few(_ka_55=1e-4, r250_m65_rate=0.01),
                "seismicity + subduction distance": lambda: Few(_ka_55=1e-4, pb_sub_dist=50.0), "Phase 1 method": models()["p1"]}
        out = base_frame(cube, t, TEST)
        for k, v in rolling(t, make, TEST, FROZEN).items():
            out[k] = v
        train = t[t["year"] <= FROZEN[1]]["y"].sum()
        for n in make:
            s = score_table(out, [n])
            c = compare(out, n, "seismicity", 2000) if n != "seismicity" else {}
            rows.append({"target": f"M{mag}+", "model": n, "active_train": train, "active_test": out["y"].sum(), **s[[*SHORT, "area_skill"]].mean(),
                         **{k: c.get(k, 0.0) for k in ("igpc", "igpc_lo", "igpc_hi", "igpc_years_won", "recall@5_lo", "recall@5_hi")}})
    return pd.DataFrame(rows)


def mainshocks() -> pd.DataFrame:
    cube, cat = get_cube(CFG), load_catalog()
    cat = cat[cat["mag"] >= 5.5].reset_index(drop=True)
    t = relabel(make_table(cube, TEST[-1]), cube, labels_from(cat[decluster(cat)], cube))
    return scores(fit_predict(t, cube, MAIN), MAIN).reset_index()


def tectonic_class(grid: Grid) -> np.ndarray:
    """Setting of each cell: type of the nearest PB2002 step within 200 km of the centre, otherwise plate interior by land or sea."""
    from matplotlib.path import Path
    pb = load_pb2002()
    mid = unit(*pb[["lat1", "lon1"]].to_numpy().T) + unit(*pb[["lat2", "lon2"]].to_numpy().T)
    d, i = cKDTree(mid / np.linalg.norm(mid, axis=1, keepdims=True)).query(unit(grid.lat, grid.lon))
    name = {"OSR": "ocean ridge", "OTF": "ocean transform", "SUB": "subduction", "CCB": "continental collision", "CTF": "continental transform",
            "CRB": "continental rift", "OCB": "ocean convergence"}
    near = pb["cls"].map(name).to_numpy()[i]
    land = np.zeros(grid.n, bool)
    for f in json.loads((EXTERNAL / "countries_110m.geojson").read_text(encoding="utf-8"))["features"]:
        c = f["geometry"]["coordinates"]
        for poly in [c] if f["geometry"]["type"] == "Polygon" else c:
            inside = Path(np.array(poly[0])[:, :2]).contains_points(np.column_stack([grid.lon, grid.lat]))
            for hole in poly[1:]:
                inside &= ~Path(np.array(hole)[:, :2]).contains_points(np.column_stack([grid.lon, grid.lat]))
            land |= inside
    return np.where(chord_to_km(d) <= 200, near, np.where(land, "continental interior", "ocean interior"))


def slices() -> pd.DataFrame:
    """Where does each new model gain or lose against Phase 1? Top-5% selections are global; saved test predictions are used."""
    p, names = load("test")
    cube, g = get_cube(CFG), Grid(CFG["grid"]["deg"])
    new = [n for n in ("p1_strain", "smooth_strain_linear", "p1_early", "p1_strain_early") if n in names]
    sel = {n: np.concatenate([top_weights(d[n].to_numpy(), 0.05) for _, d in p.groupby("year")]) for n in ["smooth", "p1", *new]}
    past = np.concatenate([cube.past(t)["n55"].sum(1) for t in TEST])
    region = np.full(len(p), "elsewhere", dtype=object)
    for r, f in reversed(REGIONS.items()):
        region[f(p["lat"].to_numpy(), p["lon"].to_numpy())] = r
    from src.phase2.strain import load_gsrm, strain_features
    cover = strain_features(load_gsrm(), g)["gs_cover"].to_numpy()[p["cell"]]
    early = labels_early(g)[p["cell"]]
    group = {"setting": tectonic_class(g)[p["cell"]], "region": region,
             "earlier M5.5+ in cell": np.select([past == 0, past <= 2, past <= 10], ["none", "1-2", "3-10"], "over 10"),
             "first-time cells": np.select([past > 0, early], ["(seen since 1973)", "none since 1973, M5.5+ in 1904-1972"], "none in 1904-now"),
             "strain coverage": np.select([cover == 0, cover < 1], ["rigid by assumption", "partly deforming"], "fully deforming")}
    y, rows = p["y"].to_numpy(float), []
    for kind, lab in group.items():
        for v in pd.unique(lab):
            m = lab == v
            q = p[m].reset_index(drop=True)
            if y[m].sum() < 5:
                continue
            row = {"slice": kind, "value": v, "cell_years": m.sum(), "active": y[m].sum(), "expected_p1": p["p1"][m].sum(),
                   **{f"recall@5 {n}": (s[m] * y[m]).sum() / y[m].sum() for n, s in sel.items()}}
            for n in new:
                c = compare(q, n, "p1", 1000)
                row |= {f"igpc {n}": c["igpc"], f"lo {n}": c["igpc_lo"], f"hi {n}": c["igpc_hi"], f"expected {n}": p[n][m].sum()}
            c = compare(q, "p1", "smooth", 1000)
            rows.append(row | {"igpc p1 vs smooth": c["igpc"], "lo p1 vs smooth": c["igpc_lo"]})
    # Coverage of events by size.
    e = load_catalog()
    e = e[(e["mag"] >= 5.5) & e["time"].dt.year.isin(TEST)]
    pos = (e["time"].dt.year.to_numpy() - TEST[0]) * g.n + g.index(e["latitude"], e["longitude"])
    for lo, hi in ((5.5, 6.0), (6.0, 6.5), (6.5, 7.0), (7.0, 10.0)):
        k = pos[((e["mag"] >= lo) & (e["mag"] < hi)).to_numpy()]
        rows.append({"slice": "event coverage", "value": f"M{lo}-{hi}", "active": len(k), **{f"recall@5 {n}": s[k].mean() for n, s in sel.items()}})
    return pd.DataFrame(rows)


def why() -> pd.DataFrame:
    """Why so little? (a) how well the Phase 1 features predict strain in regions left out of the fit, (b) first-time cells with all 18 years pooled.

    (b) was added after the test scores were seen, because 105 cells are few. It is exploratory, and its first years are retrospective.
    """
    import lightgbm as lgb
    cube = get_cube(CFG)
    t = make_table(cube, 2018, 2018)
    t = t[t["gs_cover"] > 0].reset_index(drop=True)
    block = (cube.grid.lat // 15).astype(int) * 100 + (cube.grid.lon // 15).astype(int)
    fold = pd.factorize(block[t["cell"]])[0] % 5
    rows = []
    for col in ("gs_total", "gs_r250", "gs_mean", "gs_style"):
        y = t[col].fillna(0).to_numpy(float) if col == "gs_style" else np.log(t[col].to_numpy(float) + 0.1)
        for name, cols in (("all Phase 1 features", FEATURES), ("plate features only", ["pb_dist", "pb_speed", "pb_sub_dist", "area", "abs_lat"])):
            hat = np.zeros(len(t))
            for k in range(5):
                m = lgb.train({"verbose": -1, "num_leaves": 16, "learning_rate": .05, "min_data_in_leaf": 20, "num_threads": 1, "seed": 0},
                              lgb.Dataset(t.loc[fold != k, cols].to_numpy(), y[fold != k]), 200)
                hat[fold == k] = m.predict(t.loc[fold == k, cols].to_numpy())
            rows.append({"question": f"R2 of {col} from {name}", "value": 1 - ((y - hat) ** 2).sum() / ((y - y.mean()) ** 2).sum()})
    p = pd.concat([load("dev")[0], load("test")[0]], ignore_index=True)
    past = np.concatenate([cube.past(y)["n55"].sum(1) for y in (*YEARS["dev"], *TEST)])
    for lab, m in (("first-time cells 2008-2025", past == 0), ("first-time cells 2015-2025", (past == 0) & (p["year"] >= 2015))):
        q = p[m].reset_index(drop=True)
        c = compare(q, "p1_strain", "p1", 2000)
        rows.append({"question": f"gain of strain, {lab}", "value": c["igpc"], "lo": c["igpc_lo"], "hi": c["igpc_hi"], "n": q["y"].sum()})
    return pd.DataFrame(rows)


def labels_early(g: Grid) -> np.ndarray:
    c = load_iscgem()
    c = c[(c["time"].dt.year <= 1972) & (c["mag"] >= 5.5)]
    return np.bincount(g.index(c["latitude"], c["longitude"]), minlength=g.n) > 0


STUDIES = {f.__name__: f for f in (seeds, heldout, labels, history, m7, mainshocks, slices, why)}

if __name__ == "__main__":
    for name in sys.argv[1:] or STUDIES:
        t0 = time.time()
        STUDIES[name]().to_csv(OUT / f"{name}.csv", index=False)
        log.info("%s: %.0fs", name, time.time() - t0)
