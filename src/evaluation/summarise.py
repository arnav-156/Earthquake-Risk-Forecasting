"""Turn saved backtest predictions into the result tables.

    python -m src.evaluation.summarise dev    # 2008-2017, used for every choice
    python -m src.evaluation.summarise test   # 2018-2025, read after the choice was frozen
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.common import EXTERNAL, RESULTS, load_config
from src.evaluation.backtest import load_predictions
from src.evaluation.metrics import calibration, calibration_line, compare, ece, score_table
from src.features.build import gear1_rate
from src.models.zoo import LogRate
from src.spatial.grid import Grid


def with_gear1(pred: pd.DataFrame, names: list[str], cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Add the published GEAR1 model, given fair probabilities by a two-number fit on 2008-2017."""
    if not (EXTERNAL / "gear1_m595.npy").exists():
        return pred, names
    pred = pred.assign(rate=gear1_rate(Grid(cfg["grid"]["deg"], cfg["grid"]["equal_area"]))[pred["cell"]])
    m = LogRate("rate", 1e-6).fit(pred[pred["year"] <= cfg["backtest"]["dev_years"][1]])
    return pred.assign(gear1=m.predict(pred)), names + ["gear1"]


def main(which: str) -> None:
    cfg = load_config()
    pred, names = with_gear1(*load_predictions(), cfg)
    lo, hi = cfg["backtest"][f"{which}_years"]
    pred = pred[pred["year"].between(lo, hi)].reset_index(drop=True)
    by_year = score_table(pred, names)
    by_year.to_csv(RESULTS / f"{which}_by_year.csv", index=False)
    mean = by_year.drop(columns="year").groupby("model").mean()
    y = pred["y"].to_numpy(float)
    for n in names:
        a, b = calibration_line(y, pred[n].to_numpy())
        mean.loc[n, ["ece", "cal_intercept", "cal_slope"]] = ece(y, pred[n].to_numpy()), a, b
    mean = mean.sort_values("log_loss")
    mean.to_csv(RESULTS / f"{which}_scores.csv")
    cols = ["precision@1", "recall@1", "precision@5", "recall@5", "event_cov@5", "area_recall@5", "pr_auc", "roc_auc", "brier", "log_loss", "forecast_over_observed", "cal_slope"]
    print(mean[cols].round(4).to_string())
    refs = [r for r in ("hist_freq", "smooth55_adapt", "gear1") if r in names]
    c = pd.DataFrame([compare(pred, n, r) for r in refs for n in names if n != r])
    c.to_csv(RESULTS / f"{which}_compare.csv", index=False)
    show = c[c["b"] != "gear1"] if which == "dev" else c
    print(show.assign(**{k: show[k].map(lambda v: f"{v:+.4f}") for k in show.columns if show[k].dtype == float}).to_string(index=False))
    if which == "test":
        pd.concat([calibration(y, pred[n].to_numpy()).assign(model=n) for n in names]).to_csv(RESULTS / "calibration.csv", index=False)


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main(sys.argv[1])
