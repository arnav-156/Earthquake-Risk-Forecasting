"""Rolling-origin backtest: for each target year, train on earlier years only, then predict it.

    python -m src.evaluation.backtest --models hist_freq smooth5_adapt hgb --years 2008 2025
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from src.common import RESULTS, get_logger, load_config
from src.features.build import Cube, build_table, get_cube, gear1_rate
from src.models.zoo import thin, zoo

log = get_logger("backtest")
PRED = RESULTS / "predictions"


def base_frame(cube: Cube, table: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    out = table.loc[table["year"].isin(years), ["cell", "year", "y", "count", "area"]].reset_index(drop=True)
    out["lat"], out["lon"] = cube.grid.lat[out["cell"]], cube.grid.lon[out["cell"]]
    return out


def rolling(table: pd.DataFrame, factories: dict[str, Callable[[], Any]], years: list[int],
            frozen_train: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    """Predictions for `years` stacked in year order. `frozen_train` = one fixed training range."""
    out: dict[str, list[np.ndarray]] = {k: [] for k in factories}
    yr = table["year"].to_numpy()
    fitted: dict[str, Any] = {}
    for t in years:
        lo, hi = frozen_train or (int(yr.min()), t - 1)
        if hi >= t:
            raise ValueError("training range reaches the target year")
        test = table[yr == t]
        train = None if (frozen_train and fitted) else thin(table[(yr >= lo) & (yr <= hi)])
        for name, make in factories.items():
            if train is not None:
                fitted[name] = make().fit(*train)
            out[name].append(fitted[name].predict(test))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--years", nargs=2, type=int, required=True)
    ap.add_argument("--tag", default="ref")
    a = ap.parse_args()
    cfg = load_config()
    if a.years[1] >= cfg["backtest"]["lockbox_year"]:
        raise SystemExit("the lockbox year is scored only by src.evaluation.final")
    cube = get_cube(cfg)
    years = list(range(a.years[0], a.years[1] + 1))
    table = build_table(cube, range(cfg["backtest"]["first_target"], years[-1] + 1))
    PRED.mkdir(parents=True, exist_ok=True)
    models = zoo(cfg["seed"])
    for name in a.models:
        t = time.time()
        out = base_frame(cube, table, years)
        out[name] = rolling(table, {name: models[name]}, years)[name]
        out.to_parquet(PRED / f"{a.tag}__{name}.parquet", index=False)
        log.info("%s: %.0fs", name, time.time() - t)


def load_predictions(tag: str = "ref") -> tuple[pd.DataFrame, list[str]]:
    """Join saved per-model files on (cell, year)."""
    files = sorted(PRED.glob(f"{tag}__*.parquet"))
    names = [f.stem.split("__")[1] for f in files]
    out = pd.read_parquet(files[0])
    for f, n in zip(files[1:], names[1:]):
        d = pd.read_parquet(f, columns=["cell", "year", n])
        out = out.merge(d, on=["cell", "year"], validate="one_to_one")
    return out, names


def gear1_column(cube: Cube, table: pd.DataFrame) -> np.ndarray:
    return gear1_rate(cube.grid)[table["cell"]]


if __name__ == "__main__":
    main()
