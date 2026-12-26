"""Static figures for the report, drawn only from saved result files.

    python -m src.visualization.figures
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.common import FIGURES, PROCESSED, RESULTS, load_config
from src.evaluation.backtest import load_predictions
from src.evaluation.metrics import top_weights
from src.preprocessing.clean import load_catalog
from src.spatial.grid import Grid

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#ffffff", "#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c"]
EDGES = [0, .01, .02, .05, .1, .2, .4, .7, 1]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlelocation": "left", "legend.frameon": False})
CFG = load_config()
FINAL = CFG["final_model"]
SHOW = {"hist_freq": ("History only", ORANGE), "smooth55_adapt": ("Smoothed history", AQUA), FINAL: ("Final model", BLUE)}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=130)
    plt.close(fig)


def by_year() -> None:
    d = pd.read_csv(RESULTS / "test_by_year.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, col, title in ((ax[0], "recall@5", "Active cells inside the top 5% of cells"), (ax[1], "pr_auc", "Precision-recall AUC")):
        for m, (lab, c) in SHOW.items():
            g = d[d["model"] == m]
            a.plot(g["year"], g[col], color=c, lw=2, marker="o", ms=5, label=lab)
        a.set_title(title); a.set_ylim(0, 1); a.legend(loc="lower left")
    save(fig, "by_year")


def concentration() -> None:
    p, _ = load_predictions()
    lo, hi = CFG["backtest"]["test_years"]
    p = p[p["year"].between(lo, hi)]
    fr = np.array([.005, .01, .02, .03, .05, .075, .1, .15, .2, .3])
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, (lab, c) in SHOW.items():
        r = [np.mean([(top_weights(g[m].to_numpy(), f) * g["y"]).sum() / g["y"].sum() for _, g in p.groupby("year")]) for f in fr]
        ax.plot(fr * 100, r, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.axvline(5, color=INK2, lw=1); ax.annotate("top 5%", (5, .05), xytext=(4, 0), textcoords="offset points", color=INK2)
    ax.set(xlabel="share of cells selected (%)", ylim=(0, 1)); ax.set_title(f"Share of active cells captured, mean {lo}-{hi}"); ax.legend(loc="lower right")
    save(fig, "concentration")


def reliability() -> None:
    c = pd.read_csv(RESULTS / "calibration.csv")
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([1e-4, 1], [1e-4, 1], color=INK2, lw=1)
    for m, (lab, col) in SHOW.items():
        g = c[c["model"] == m]
        ax.errorbar(g["forecast"], g["observed"], yerr=1.96 * g["se"], color=col, lw=1.5, marker="o", ms=5, label=lab)
    lim = (c.loc[c["model"] == FINAL, "forecast"].min() / 2, 1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="forecast probability", ylabel="observed frequency")
    ax.set_title("Calibration, 2018-2025 (line = perfect)"); ax.legend()
    save(fig, "calibration")


def ablation() -> None:
    d = pd.read_csv(RESULTS / "ablation.csv")
    d = d[d["variant"] != "all features"]
    order = d[d["model"] == "logreg"].sort_values("d_igpc")["variant"].tolist()
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    for k, (m, lab, c) in enumerate((("logreg", "Logistic regression", BLUE), ("hgb", "Boosted trees", ORANGE))):
        g = d[d["model"] == m].set_index("variant").loc[order]
        yy = np.arange(len(g)) + (k - .5) * .3
        ax.errorbar(g["d_igpc"], yy, xerr=[g["d_igpc"] - g["d_igpc_lo"], g["d_igpc_hi"] - g["d_igpc"]], fmt="o", ms=5, color=c, label=lab)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(len(order)), order); ax.legend()
    ax.set_xlabel("change in log-likelihood per active cell against all features (left = worse)")
    ax.set_title("Feature ablation, 2018-2025, 95% intervals")
    save(fig, "ablation")


def risk_map() -> None:
    f, g = pd.read_csv(PROCESSED / "forecast.csv"), Grid(CFG["grid"]["deg"])
    n = int(180 / g.deg)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    im = ax.imshow(f["probability"].to_numpy().reshape(n, 2 * n), origin="lower", extent=(-180, 180, -90, 90),
                   cmap=ListedColormap(RAMP), norm=BoundaryNorm(EDGES, 8), interpolation="nearest")
    ax.grid(False); ax.set(xlabel="longitude", ylabel="latitude")
    ax.set_title(f"Probability of at least one M5.5+ earthquake per 2 degree cell, {int(f['year'].iloc[0])}")
    cb = fig.colorbar(im, ax=ax, shrink=.8, ticks=EDGES); cb.ax.set_yticklabels([f"{e:.0%}" for e in EDGES])
    save(fig, "forecast_map")


if __name__ == "__main__":
    for f in (by_year, concentration, reliability, ablation, risk_map):
        f()
