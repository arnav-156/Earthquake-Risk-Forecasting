"""Train the final model, save it, and produce the next-window forecast.

    python -m src.models.pipeline train     # fit on every labelled year, write models/
    python -m src.models.pipeline predict   # load models/, write data/processed/forecast.csv
"""
from __future__ import annotations

import datetime as dt
import json
import platform
import sys

import joblib
import numpy as np
import sklearn

from src.common import MODELS, PROCESSED, get_logger, load_config
from src.features.build import build_table, get_cube
from src.models.zoo import thin, zoo
from src.preprocessing.clean import load_catalog

log = get_logger("pipeline")
N_BOOT = 20


def train() -> None:
    cfg = load_config()
    cube, z, name = get_cube(cfg), zoo(cfg["seed"]), cfg["final_model"]
    table = build_table(cube, range(cfg["backtest"]["first_target"], cube.last + 1))
    data, w = thin(table)
    years = table["year"].unique()
    rng = np.random.default_rng(cfg["seed"])
    boots = []
    for _ in range(N_BOOT):  # resample whole years: captures fitting uncertainty only
        n = np.bincount(rng.integers(0, len(years), len(years)), minlength=len(years))
        wb = w * n[data["year"].to_numpy() - years[0]]
        boots.append(z[name]().fit(data[wb > 0], wb[wb > 0]))
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"final": z[name]().fit(data, w), "baseline": z["hist_freq"]().fit(data, w), "bootstrap": boots},
                MODELS / "final.joblib", compress=3)
    meta = {"model": name, "target": f"at least one M{cfg['target_magnitude']}+ earthquake in a {cfg['grid']['deg']} degree cell in 12 months",
            "train_years": [int(years[0]), int(years[-1])], "forecast_year": cube.last + 1,
            "catalog_end": str(load_catalog()["time"].max()), "config": cfg, "python": platform.python_version(),
            "sklearn": sklearn.__version__, "trained_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (MODELS / "final.json").write_text(json.dumps(meta, indent=1))
    log.info("saved %s trained on %d-%d", name, years[0], years[-1])


def predict() -> None:
    meta, m = json.loads((MODELS / "final.json").read_text()), joblib.load(MODELS / "final.joblib")
    cube, year = get_cube(meta["config"]), meta["forecast_year"]
    x = build_table(cube, range(year, year + 1))
    spread = np.quantile([b.predict(x) for b in m["bootstrap"]], [0.05, 0.95], axis=0)
    b = cube.grid.bounds
    out = x[["cell", "year"]].assign(lat_min=b[:, 0], lat_max=b[:, 1], lon_min=b[:, 2], lon_max=b[:, 3],
                                     probability=m["final"].predict(x), fit_p05=spread[0], fit_p95=spread[1],
                                     history_only=m["baseline"].predict(x))
    out.round(6).to_csv(PROCESSED / "forecast.csv", index=False)
    log.info("%d forecast: %.0f active cells expected, highest probability %.2f", year, out["probability"].sum(), out["probability"].max())


if __name__ == "__main__":
    {"train": train, "predict": predict}[sys.argv[1]]()
