"""Phase 2 figures from saved results. Strain is drawn in its own colours and never as a probability.

    python -m src.phase2.figures
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.common import EXTERNAL
from src.evaluation.metrics import calibration, top_weights
from src.phase2.catalogs import OUT
from src.phase2.experiments import load
from src.phase2.strain import load_gsrm, strain_features
from src.spatial.grid import Grid
from src.visualization.figures import AQUA, BLUE, INK2, ORANGE

NAMES = {"smooth": "Smoothed seismicity", "smooth_strain_linear": "Smoothed + strain, logistic", "smooth_strain_trees": "Smoothed + strain, trees",
         "strain_linear": "Strain only, logistic", "strain_trees": "Strain only, trees", "logreg_strain": "Phase 1 features + strain, logistic",
         "p1_strain": "Phase 1 + strain (candidate)", "p1_strain_v22": "Phase 1 + strain v2.2", "p1_early": "Phase 1 + record 1930-1972",
         "p1_strain_early": "Phase 1 + strain + record", "p1_noplate": "Phase 1 without plate features", "p1_noplate_strain": "Strain in place of plate features"}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def gains() -> None:
    d = {w: pd.read_csv(OUT / f"{w}_scores.csv", index_col=0) for w in ("dev", "test")}
    names = [n for n in NAMES if n in d["test"].index and not n.startswith("strain")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(names))[::-1]
    for w, c, dy, lab in (("dev", INK2, .16, "2008-2017, used to choose"), ("test", BLUE, -.16, "2018-2025")):
        v = d[w].loc[names]
        ax.errorbar(v["igpc_vs_p1"], y + dy, xerr=[v["igpc_vs_p1"] - v["igpc_lo_vs_p1"], v["igpc_hi_vs_p1"] - v["igpc_vs_p1"]], fmt="o", ms=6, lw=2, color=c, label=lab)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [NAMES[n] for n in names]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("information gain over the frozen Phase 1 model, nats per active cell (95% interval)")
    ax.set_title("What strain rate adds"); ax.legend(loc="lower left")
    save(fig, "gains")


def basemap(ax: plt.Axes) -> None:
    for f in json.loads((EXTERNAL / "countries_110m.geojson").read_text(encoding="utf-8"))["features"]:
        g = f["geometry"]["coordinates"]
        for poly in [g] if f["geometry"]["type"] == "Polygon" else g:
            ax.plot(*np.array(poly[0])[:, :2].T, color="#8a8a8a", lw=.4)
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xticks=[], yticks=[]); ax.grid(False)


def maps() -> None:
    g = Grid(2.0)
    f = strain_features(load_gsrm(), g)
    p, _ = load("test")
    diff = (p["p1_strain"] - p["p1"]).groupby(p["cell"]).mean().to_numpy()
    fig, ax = plt.subplots(2, 1, figsize=(9, 9.6))
    lon, lat = np.arange(-180, 181, 2), np.arange(-90, 91, 2)
    edges = [0, 3, 10, 30, 100, 300, 1000, 10000]
    cm = ListedColormap(["#f0ecf7", "#d9cfee", "#bba8e0", "#9a7fcf", "#7a58b8", "#5b3a98", "#3b2169"]); cm.set_bad("#ffffff")
    m = ax[0].pcolormesh(lon, lat, np.ma.masked_invalid(f["gs_mean"].to_numpy().reshape(90, 180)), cmap=cm, norm=BoundaryNorm(edges, cm.N))
    basemap(ax[0]); fig.colorbar(m, ax=ax[0], shrink=.7, label="strain rate, 1e-9 per year", ticks=edges, format="%g")
    ax[0].set_title("Input: GSRM v2.1 strain rate (white = assumed rigid, not measured)")
    e = np.array([-.2, -.05, -.02, -.01, -.003, .003, .01, .02, .05, .2])
    cm = ListedColormap(["#a63d0f", "#e76624", "#f59b70", "#fbd3bf", "#f1f1f1", "#c6defa", "#84b9f3", "#338ced", "#0f4a96"])
    m = ax[1].pcolormesh(lon, lat, diff.reshape(90, 180), cmap=cm, norm=BoundaryNorm(e, cm.N))
    basemap(ax[1]); fig.colorbar(m, ax=ax[1], shrink=.7, label="change in probability", ticks=e, format="%g")
    ax[1].set_title("Effect: Phase 1 + strain minus Phase 1, mean forecast 2018-2025")
    save(fig, "maps")


def quality() -> None:
    p, _ = load("test")
    show = {"smooth": ("Smoothed seismicity", AQUA), "p1": ("Phase 1", ORANGE), "p1_strain": ("Phase 1 + strain", BLUE)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    fr = np.array([0, .0025, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3])
    for n, (lab, c) in show.items():
        t = calibration(p["y"].to_numpy(float), p[n].to_numpy(float))
        ax[0].errorbar(t["forecast"], t["observed"], yerr=1.96 * t["se"], color=c, lw=1.5, marker="o", ms=5, label=lab)
        miss = [1 - np.mean([(top_weights(d[n].to_numpy(), a, d["area"].to_numpy()) * d["y"]).sum() / d["y"].sum() for _, d in p.groupby("year")]) if a else 1 for a in fr]
        ax[1].plot(fr * 100, miss, color=c, lw=2, marker="o", ms=4, label=lab)
    ax[0].plot([1e-4, 1], [1e-4, 1], color=INK2, lw=1)
    ax[0].set(xscale="log", yscale="log", xlim=(3e-5, 1), ylim=(3e-5, 1), xlabel="forecast probability", ylabel="observed frequency")
    ax[0].set_title("Calibration, 2018-2025 (line = perfect)"); ax[0].legend()
    ax[1].plot([0, 30], [1, .7], color=INK2, lw=1)
    ax[1].set(xlabel="share of the Earth's area selected (%)", ylabel="share of active cells missed", ylim=(0, 1))
    ax[1].set_title("Molchan diagram (line = no skill)"); ax[1].legend()
    save(fig, "quality")


def catalogs() -> None:
    y = pd.read_csv(OUT / "catalog_yearly_counts.csv", index_col=0).loc[1973:2025]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for c, lab, col in (("comcat_5.5", "ComCat, preferred magnitude", ORANGE), ("iscgem_5.5", "ISC-GEM Mw (to 2021)", AQUA), ("gcmt_5.5", "Global CMT Mw (from 1976)", BLUE)):
        ax.plot(y.index, y[c], color=col, lw=2, label=lab)
    ax.set_ylim(0); ax.set_title("Events of magnitude 5.5 or more per year, by catalog"); ax.legend(loc="lower right")
    save(fig, "catalogs")


if __name__ == "__main__":
    for f in (gains, maps, quality, catalogs):
        f()
