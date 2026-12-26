"""GSRM strain rate on the forecast grid. Static features, one row per cell.

GSRM gives the horizontal strain rate tensor on 0.25 x 0.2 degree cells of the deforming zones only. Tension is positive.
The rest of the Earth is rigid by assumption, which is not a measurement: `gs_cover` says how much of a forecast cell
deforms, and averages are NaN where nothing does.

gs_cover   share of the cell's area inside deforming zones
gs_mean    mean second invariant sqrt(exx^2 + eyy^2 + 2 exy^2) of the deforming part, 1e-9 per year
gs_total   sum of area times max(|e1|, |e2|, |e1 + e2|), the quantity that sets geodetic moment (Savage and Simpson 1997),
           before the unknown rigidity and coupled thickness; 1e-9 per year x 1e4 km2; 0 where all is rigid by assumption
gs_r250    the same sum within 250 km of the cell centre
gs_style   (e1 + e2) / max(|e1|, |e2|) of the mean tensor: about -1 thrust, 0 strike-slip, +1 extension
gs_snr     mean second invariant over its mean formal standard deviation; NaN where GSRM gives no uncertainty
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.phase2.acquire import P2
from src.spatial.grid import EARTH_KM, Grid, chord, unit

DLAT, DLON = 0.2, 0.25
STRAIN = ["gs_cover", "gs_mean", "gs_total", "gs_r250", "gs_style", "gs_snr"]


def load_gsrm(version: str = "2.1") -> pd.DataFrame:
    return pd.read_parquet(P2 / f"gsrm_v{version}.parquet").astype(float)


def strain_features(g: pd.DataFrame, grid: Grid) -> pd.DataFrame:
    # GSRM midpoints can lie exactly on a forecast cell edge, so each cell is split into 4 x 4 points.
    off = (np.arange(4) + 0.5) / 4 - 0.5
    oy, ox = (a.ravel() for a in np.meshgrid(off * DLAT, off * DLON, indexing="ij"))
    lat = (g["lat"].to_numpy()[:, None] + oy).ravel()
    lon = (g["lon"].to_numpy()[:, None] + ox).ravel()
    lon = (lon + 180) % 360 - 180
    area = (EARTH_KM * np.radians(DLAT)) * (EARTH_KM * np.radians(DLON)) * np.cos(np.radians(lat)) / 16
    rep = lambda x: np.repeat(np.asarray(x, float), 16)
    cell = grid.index(lat, lon)

    def total(v: np.ndarray) -> np.ndarray:
        return np.bincount(cell, v * area, grid.n)

    inv = np.sqrt(g["exx"] ** 2 + g["eyy"] ** 2 + 2 * g["exy"] ** 2).to_numpy()
    moment = np.maximum.reduce([g["e1"].abs(), g["e2"].abs(), (g["e1"] + g["e2"]).abs()])
    deform = np.bincount(cell, area, grid.n)
    f = pd.DataFrame({"gs_cover": np.minimum(deform / grid.area_km2, 1.0)})
    with np.errstate(invalid="ignore", divide="ignore"):
        f["gs_mean"] = total(rep(inv)) / deform
        f["gs_total"] = total(rep(moment)) / 1e4
        tree = cKDTree(unit(g["lat"], g["lon"]))
        near = tree.query_ball_point(unit(grid.lat, grid.lon), chord(250.0), workers=-1)
        w = moment * area[::16] * 16 / 1e4
        f["gs_r250"] = [w[i].sum() for i in near]
        xx, yy, xy = (total(rep(g[c])) / deform for c in ("exx", "eyy", "exy"))
        mid, rad = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
        f["gs_style"] = 2 * mid / np.maximum(np.abs(mid + rad), np.abs(mid - rad))
        sd = np.sqrt(g["sd_exx"] ** 2 + g["sd_eyy"] ** 2 + 2 * g["sd_exy"] ** 2).to_numpy()
        known = np.where(sd > 0, 1.0, 0.0)
        f["gs_snr"] = np.where(total(rep(known)) > 0, total(rep(inv * known)) / total(rep(sd)), np.nan)
    return f.astype(np.float32)
