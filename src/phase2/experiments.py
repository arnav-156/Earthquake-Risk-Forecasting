"""Phase 2 backtests. Same rolling origin, features, model settings and metrics as Phase 1, plus new information.

    python -m src.phase2.experiments run dev  p1 p1_strain ...    # saves reports/phase2/predictions/dev__NAME.parquet
    python -m src.phase2.experiments run test ...
    python -m src.phase2.experiments score dev|test
"""
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import RESULTS, get_logger, load_config
from src.evaluation.backtest import base_frame, rolling
from src.evaluation.metrics import calibration_line, compare, score_table
from src.features.build import FEATURES, GROUPS, Cube, build_table, get_cube
from src.models.zoo import LogRate, Residual, design
from src.phase2.catalogs import OUT, load_iscgem
from src.phase2.strain import STRAIN, load_gsrm, strain_features
from src.spatial.grid import Grid, kernel_matrices

log = get_logger("phase2")
CFG = load_config()
SEED, FIRST = CFG["seed"], CFG["backtest"]["first_target"]
YEARS = {k: list(range(CFG["backtest"][f"{k}_years"][0], CFG["backtest"][f"{k}_years"][1] + 1)) for k in ("dev", "test")}
PRED2 = OUT / "predictions"
EARLY = ["early_m65", "early_m56"]
S22 = [f"{c}_v22" for c in STRAIN]
NO_PLATE = [f for f in FEATURES if f not in GROUPS["tectonic"][:3]]


def early_features(grid: Grid) -> pd.DataFrame:
    """Smoothed ISC-GEM seismicity from before the Phase 1 history: M6.5+ of 1930-1972 and M5.6+ of 1964-1972, per year.

    The ranges follow the completeness published for ISC-GEM (5.6 from 1964; Di Giacomo et al. 2015) and stable yearly counts of M6.5+.
    """
    c = load_iscgem()
    yr, out = c["time"].dt.year, {}
    for name, lo, mag, h in (("early_m65", 1930, 6.5, 100.0), ("early_m56", 1964, 5.6, 50.0)):
        e = c[yr.between(lo, 1972) & (c["mag"] >= mag)]
        k = kernel_matrices(grid, e["latitude"].to_numpy(), e["longitude"].to_numpy(), (h,))[0]
        out[name] = np.asarray(k.sum(1)).ravel() / (1973 - lo)
    return pd.DataFrame(out).astype(np.float32)


def static_columns(grid: Grid) -> pd.DataFrame:
    s = strain_features(load_gsrm(), grid)
    s22 = strain_features(load_gsrm("2.2"), grid).set_axis(S22, axis=1)
    return pd.concat([s, s22, early_features(grid)], axis=1).assign(_one=np.float32(1))


def make_table(cube: Cube, last: int, first: int = FIRST, label: np.ndarray | None = None, static: pd.DataFrame | None = None) -> pd.DataFrame:
    t = build_table(cube, range(first, last + 1), label)
    s = static_columns(cube.grid) if static is None else static
    for c in s:
        t[c] = np.tile(s[c].to_numpy(), last - first + 1)
    return t


class LinearPlus:
    """Logistic regression on log features plus strain terms. Missing values are set to 0 next to a missing indicator."""

    def __init__(self, cols: list[str], strain: bool = True) -> None:
        self.cols, self.strain = cols, strain
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200, solver="newton-cholesky"))

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        x = [design(df, self.cols)] if self.cols else []
        if self.strain:
            x.append(np.column_stack([df["gs_cover"], np.log(df["gs_total"] + 0.1), np.log(df["gs_r250"] + 0.1), df["gs_cover"] > 0,
                                      df["gs_style"].fillna(0), df["gs_snr"].fillna(0), df["gs_snr"].isna()]).astype(float))
        return np.hstack(x)

    def fit(self, df: pd.DataFrame, w: np.ndarray | None = None) -> "LinearPlus":
        self.m.fit(self._x(df), df["y"], logisticregression__sample_weight=w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._x(df))[:, 1]


def models(seed: int = SEED) -> dict[str, Callable[[], Any]]:
    r = lambda cols, base="_ka_55", s=seed: Residual(base=base, cols=cols, seed=s)
    return {
        # Phase 1 references
        "hist_freq": lambda: LogRate("rate_long", 0.01), "smooth": lambda: LogRate("_ka_55"), "p1": lambda: r(FEATURES),
        # Strain on its own: one variable, linear, trees starting from the global mean
        "strain_rate": lambda: LogRate("gs_r250", 0.1), "strain_linear": lambda: LinearPlus([]), "strain_trees": lambda: r(STRAIN, "_one"),
        # Smoothed seismicity plus strain
        "smooth_strain_linear": lambda: LinearPlus(["_ka_55"]), "smooth_strain_trees": lambda: r(STRAIN),
        # Phase 1 plus new information
        "logreg": lambda: LinearPlus(FEATURES, False), "logreg_strain": lambda: LinearPlus(FEATURES),
        "p1_strain": lambda: r(FEATURES + STRAIN), "p1_strain_v22": lambda: r(FEATURES + S22),
        "p1_early": lambda: r(FEATURES + EARLY), "p1_strain_early": lambda: r(FEATURES + STRAIN + EARLY),
        # Is strain a substitute for the plate-boundary features?
        "p1_noplate": lambda: r(NO_PLATE), "p1_noplate_strain": lambda: r(NO_PLATE + STRAIN),
    }


def run(which: str, names: list[str]) -> None:
    PRED2.mkdir(parents=True, exist_ok=True)
    years = YEARS[which]
    todo = [n for n in names or models() if not (PRED2 / f"{which}__{n}.parquet").exists()]
    if not todo:
        return
    cube = get_cube(CFG)
    table = make_table(cube, years[-1])
    for n in todo:
        t = time.time()
        out = base_frame(cube, table, years)
        out[n] = rolling(table, {n: models()[n]}, years)[n]
        out.to_parquet(PRED2 / f"{which}__{n}.parquet", index=False)
        log.info("%s %s: %.0fs", which, n, time.time() - t)


def load(which: str) -> tuple[pd.DataFrame, list[str]]:
    names = [n for n in models() if (PRED2 / f"{which}__{n}.parquet").exists()]
    out = None
    for n in names:
        d = pd.read_parquet(PRED2 / f"{which}__{n}.parquet")
        out = d if out is None else out.assign(**{n: d[n].to_numpy()})
    return out, names


def scores(pred: pd.DataFrame, names: list[str], refs: tuple[str, ...] = ("p1", "smooth", "hist_freq"), n_boot: int = 2000) -> pd.DataFrame:
    s = score_table(pred, names).drop(columns="year").groupby("model").mean().reindex(names)
    y = pred["y"].to_numpy(float)
    for n in names:
        s.loc[n, ["cal_intercept", "cal_slope"]] = calibration_line(y, pred[n].to_numpy(float))
        for r in refs:
            c = {} if n == r else compare(pred, n, r, n_boot)
            for k in ("igpc", "igpc_lo", "igpc_hi", "igpc_years_won", "recall@5", "recall@5_lo", "recall@5_hi"):
                s.loc[n, f"{k}_vs_{r}"] = c.get(k, 0.0)
    return s


def score(which: str) -> None:
    pred, names = load(which)
    if "p1" in names:  # the rerun must equal the frozen Phase 1 predictions
        old = pd.read_parquet(RESULTS / "predictions" / "ref__residual.parquet")
        old = old[old["year"].isin(YEARS[which])]
        log.info("largest difference from the frozen Phase 1 predictions: %g", np.abs(old["residual"].to_numpy() - pred["p1"].to_numpy()).max())
    s = scores(pred, names)
    s.to_csv(OUT / f"{which}_scores.csv")
    print(s[["log_loss", "brier", "pr_auc", "recall@1", "recall@5", "precision@5", "area_recall@5", "area_skill", "cal_slope", "igpc_vs_p1", "igpc_lo_vs_p1", "igpc_hi_vs_p1",
             "igpc_years_won_vs_p1", "recall@5_vs_p1", "igpc_vs_smooth", "igpc_lo_vs_smooth"]].round(4).to_string())


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
    else:
        score(sys.argv[2])
