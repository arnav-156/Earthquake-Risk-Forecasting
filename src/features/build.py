"""Cell-window features with a hard cutoff.

For target window T the feature code receives arrays that were already cut to windows < T,
so it cannot read the target window or anything later. `tests/test_features.py` also checks
this from outside by rewriting the future and comparing features.
"""
from __future__ import annotations

import inspect
import warnings
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.common import EXTERNAL, load_config, memory
from src.ingestion.external import load_pb2002
from src.preprocessing.clean import load_catalog
from src.spatial import grid as grid_module
from src.spatial.grid import Grid, chord_to_km, counts_by_window, kernel_matrices, unit, within_radius

HS = (25.0, 50.0, 100.0, 200.0, 400.0)
KNN = 5            # neighbour that sets the adaptive bandwidth
BIN = 0.25         # events are binned to this spacing before kernel evaluation
NEVER = 99.0       # "years since" value when it never happened in the available history

# Groups drive the ablation study. Every feature belongs to exactly one group.
GROUPS: dict[str, list[str]] = {
    "own_long": ["cum_count", "rate_long", "frac_active_years"],
    "own_recent": ["prev1", "roll3", "roll5", "roll10"],
    "spatial_long": ["nb_rate", "r250_rate", "r700_rate", "k55_rate"],
    "spatial_recent": ["nb_roll5", "r250_roll3", "r700_roll3", "k55_decay"],
    "small_mag": ["rate_m5", "rate_m45", "ka_m5", "k50_m5", "k200_m5", "share_m5"],
    "small_mag_recent": ["ka_m5_prev1", "ka_m5_roll5", "ka_m5_decay"],
    "temporal": ["yrs_since_m55", "yrs_since_m65_250", "accel", "recent_vs_long"],
    "large_events": ["r250_m65_rate", "r250_m65_roll5", "maxmag_250", "maxmag_250_5y"],
    "tectonic": ["pb_dist", "pb_speed", "pb_sub_dist", "deep_frac"],
    "geometry": ["area", "abs_lat"],
}
FEATURES = [f for g in GROUPS.values() for f in g]
# The feature list of the original brief: counts, neighbours, simple temporal ratios.
BRIEF = (GROUPS["own_long"] + GROUPS["own_recent"] + GROUPS["temporal"] + GROUPS["large_events"]
         + ["nb_rate", "r250_rate", "r700_rate", "k55_rate", "nb_roll5"])


def window_index(time: pd.Series, anchor_month: int) -> np.ndarray:
    """12-month window label: the year in which the window starts."""
    return (time.dt.year - (time.dt.month < anchor_month)).to_numpy()


@dataclass
class Cube:
    """Per-cell, per-window aggregates. Axis 1 is time; column 0 is `start`."""
    grid: Grid
    start: int
    layers: dict[str, np.ndarray]
    static: dict[str, np.ndarray]

    @property
    def last(self) -> int:
        return self.start + self.layers["n55"].shape[1] - 1

    def past(self, target: int) -> dict[str, np.ndarray]:
        return {k: v[:, : target - self.start] for k, v in self.layers.items()}


def causal_knn_km(cat: pd.DataFrame, window: np.ndarray, k: int = KNN) -> np.ndarray:
    """Distance to the k-th nearest event among events up to the same window (never later ones)."""
    pts, out = unit(cat["latitude"].to_numpy(), cat["longitude"].to_numpy()), np.empty(len(cat))
    for w in np.unique(window):
        m = window == w
        seen = pts[window <= w]
        kk = min(k + 1, len(seen))
        out[m] = chord_to_km(cKDTree(seen).query(pts[m], k=[kk], workers=-1)[0][:, 0])
    return out


def _grouped_max(m, window: np.ndarray, value: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    coo = m.tocoo()
    np.maximum.at(out, (coo.row, window[coo.col]), value[coo.col].astype(np.float32))
    return out


def build_cube(cat: pd.DataFrame, grid: Grid, start: int, last: int, anchor_month: int = 1,
               target_mag: float = 5.5, boundaries: pd.DataFrame | None = None, sub_deg: float = 0.5) -> Cube:
    window = window_index(cat["time"], anchor_month)
    keep = (window >= start) & (window <= last)
    cat, window = cat[keep].reset_index(drop=True), window[keep] - start
    nw = last - start + 1
    lat, lon, mag = (cat[c].to_numpy() for c in ("latitude", "longitude", "mag"))
    cell = grid.index(lat, lon)
    big, m5, m65 = mag >= target_mag, mag >= 5.0, mag >= 6.5

    L: dict[str, np.ndarray] = {
        "n55": counts_by_window(cell[big], window[big], grid.n, nw),
        "n5": counts_by_window(cell[m5], window[m5], grid.n, nw),
        "n45": counts_by_window(cell, window, grid.n, nw),
    }
    L["nb"] = (grid.adjacency @ L["n55"]).astype(np.float32)
    onehot = np.eye(nw, dtype=np.float32)
    r250 = within_radius(grid, lat[big], lon[big], 250)
    L["r250"] = r250 @ onehot[window[big]]
    L["r700"] = within_radius(grid, lat[big], lon[big], 700) @ onehot[window[big]]
    L["max250"] = _grouped_max(r250, window[big], mag[big], (grid.n, nw))
    L["r250_m65"] = within_radius(grid, lat[m65], lon[m65], 250) @ onehot[window[m65]]

    # Time of last event inside each window, in window units from `start`.
    t0 = pd.to_datetime([f"{start + w}-{anchor_month:02d}-01" for w in range(nw + 1)], utc=True).as_unit("ns").asi8
    ts = pd.DatetimeIndex(cat["time"]).as_unit("ns").asi8
    when = window + (ts - t0[window]) / (t0[window + 1] - t0[window])
    last_t = np.full((grid.n, nw), -np.inf, np.float32)
    np.maximum.at(last_t, (cell[big], window[big]), when[big].astype(np.float32))
    L["last55"] = last_t

    # Smoothed seismicity. Kernels are computed once per occupied 0.25-degree bin.
    b = Grid(BIN).index(lat[m5], lon[m5])
    bins, inv = np.unique(b, return_inverse=True)
    fine = Grid(BIN)
    K = kernel_matrices(grid, fine.lat[bins], fine.lon[bins], HS, sub_deg=sub_deg)
    w5 = window[m5]

    def smooth(k: int, sel: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        c = np.bincount(inv[sel] * nw + w5[sel], None if weights is None else weights[sel], len(bins) * nw)
        return (K[k] @ c.reshape(len(bins), nw).astype(np.float32)).astype(np.float32)

    every, is55 = np.ones(m5.sum(), bool), big[m5]
    knn = causal_knn_km(cat[m5], w5)
    klass = np.abs(np.log(np.clip(knn, HS[0], HS[-1]))[:, None] - np.log(HS)).argmin(1)
    L["k50_m5"], L["k200_m5"] = smooth(1, every), smooth(3, every)
    L["ka_m5"] = sum(smooth(k, klass == k) for k in range(len(HS)))
    for h in (1, 2, 3):
        L[f"k55_h{int(HS[h])}"] = smooth(h, is55)
    L["ka_55"] = sum(smooth(k, is55 & (klass == k)) for k in range(len(HS)))
    L["deep_m5"] = smooth(2, every, (cat["depth"].fillna(10).to_numpy()[m5] >= 70).astype(float))
    L["k100_m5"] = smooth(2, every)
    # Global totals, so that eras with different reporting can be put on one scale.
    L["world5"] = np.bincount(w5, minlength=nw).astype(np.float32)[None, :]

    static = {"area": grid.area_km2 / 1e4, "abs_lat": np.abs(grid.lat)}
    if boundaries is not None:
        static |= boundary_features(grid, boundaries)
    return Cube(grid, start, L, static)


def boundary_features(grid: Grid, pb: pd.DataFrame) -> dict[str, np.ndarray]:
    cells = unit(grid.lat, grid.lon)
    mid = unit(*pb[["lat1", "lon1"]].to_numpy().T) + unit(*pb[["lat2", "lon2"]].to_numpy().T)
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    d, i = cKDTree(mid).query(cells)
    sub = (pb["cls"] == "SUB").to_numpy()
    return {"pb_dist": chord_to_km(d), "pb_speed": pb["speed"].to_numpy()[i],
            "pb_sub_dist": chord_to_km(cKDTree(mid[sub]).query(cells)[0])}


def _tail(x: np.ndarray, n: int) -> np.ndarray:
    return x[:, -n:].mean(1)


def _decay(x: np.ndarray, tau: float = 3.0) -> np.ndarray:
    """Exponentially weighted annual rate; weight falls by e every `tau` years."""
    w = np.exp(-np.arange(x.shape[1])[::-1] / tau)
    return x @ (w / w.sum()).astype(np.float32)


def compute_features(p: dict[str, np.ndarray], static: dict[str, np.ndarray]) -> pd.DataFrame:
    """Features at the end of the arrays in `p`. Rates are per year."""
    n = p["n55"].shape[1]
    eps = 0.05
    scale = (p["world5"].mean() / np.maximum(p["world5"], 1)).ravel()
    since = np.where(np.isfinite(m := p["last55"].max(1)), n - m, NEVER)
    has65 = p["r250_m65"] > 0
    since65 = np.where(has65.any(1), has65[:, ::-1].argmax(1), NEVER)
    f = {
        "cum_count": p["n55"].sum(1), "rate_long": p["n55"].mean(1), "frac_active_years": (p["n55"] > 0).mean(1),
        "prev1": _tail(p["n55"], 1), "roll3": _tail(p["n55"], 3), "roll5": _tail(p["n55"], 5), "roll10": _tail(p["n55"], 10),
        "nb_rate": p["nb"].mean(1), "r250_rate": p["r250"].mean(1), "r700_rate": p["r700"].mean(1), "k55_rate": p["ka_55"].mean(1),
        "nb_roll5": _tail(p["nb"], 5), "r250_roll3": _tail(p["r250"], 3), "r700_roll3": _tail(p["r700"], 3), "k55_decay": _decay(p["ka_55"]),
        "rate_m5": p["n5"].mean(1), "rate_m45": _tail(p["n45"], 10), "ka_m5": p["ka_m5"].mean(1), "k50_m5": p["k50_m5"].mean(1),
        "k200_m5": p["k200_m5"].mean(1), "share_m5": (p["ka_m5"] * scale).mean(1),
        "ka_m5_prev1": _tail(p["ka_m5"], 1), "ka_m5_roll5": _tail(p["ka_m5"], 5), "ka_m5_decay": _decay(p["ka_m5"]),
        "yrs_since_m55": since, "yrs_since_m65_250": since65,
        "accel": np.log((_tail(p["r250"], 3) + eps) / (p["r250"].mean(1) + eps)),
        "recent_vs_long": np.log((_tail(p["ka_m5"], 10) + 1e-3) / (p["ka_m5"].mean(1) + 1e-3)),
        "r250_m65_rate": p["r250_m65"].mean(1), "r250_m65_roll5": _tail(p["r250_m65"], 5),
        "maxmag_250": p["max250"].max(1), "maxmag_250_5y": p["max250"][:, -5:].max(1),
        "deep_frac": p["deep_m5"].sum(1) / np.maximum(p["k100_m5"].sum(1), 1e-6),
        **{k: v for k, v in static.items()},
    }
    # Baseline ingredients that are not model features.
    f |= {f"_{k}": p[k].mean(1) for k in ("k55_h50", "k55_h100", "k55_h200", "ka_55", "k100_m5")}
    return pd.DataFrame(f).astype(np.float32)


def build_table(cube: Cube, targets: range, label: np.ndarray | None = None) -> pd.DataFrame:
    """Long table: one row per cell and target window. y is NaN where the target is in the future."""
    counts = cube.layers["n55"] if label is None else label
    frames = []
    for t in targets:
        if t - cube.start < 10:
            raise ValueError(f"target {t} has under 10 years of history")
        df = compute_features(cube.past(t), cube.static)
        known = t <= cube.last
        df.insert(0, "cell", np.arange(cube.grid.n, dtype=np.int32))
        df.insert(1, "year", np.int32(t))
        df.insert(2, "count", counts[:, t - cube.start] if known else np.float32(np.nan))
        df.insert(3, "y", (df["count"] > 0).astype(np.float32) if known else np.float32(np.nan))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@memory.cache
def _cached_cube(deg: float, equal_area: bool, start: int, last: int, anchor: int, target_mag: float,
                 catalog_stamp: str) -> Cube:
    pb = load_pb2002()
    return build_cube(load_catalog(), Grid(deg, equal_area), start, last, anchor, target_mag, pb)


def get_cube(cfg: dict | None = None, last: int | None = None) -> Cube:
    """Cube for a configuration, cached on disk and invalidated when the catalog or cube code changes."""
    cfg = cfg or load_config()
    cat = load_catalog()
    parts = (build_cube, causal_knn_km, boundary_features, _grouped_max, window_index, grid_module)
    code = ("".join(map(inspect.getsource, parts)) + repr((HS, KNN, BIN))).encode()
    stamp = f"{len(cat)}-{cat['time'].max()}-{cat['mag'].sum():.2f}-{zlib.crc32(code)}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # joblib warns when hashing is slow
        return _cached_cube(cfg["grid"]["deg"], cfg["grid"]["equal_area"], cfg["catalog"]["history_start"],
                            last or cfg["backtest"]["lockbox_year"], cfg["window"]["anchor_month"],
                            cfg["target_magnitude"], stamp)


def gear1_rate(grid: Grid) -> np.ndarray:
    """Published GEAR1 rate of shallow M5.95+ events per cell and year. Benchmark only, never a feature.

    The file states no unit. Read as events per square metre per year it integrates to 116 events
    per year worldwide, which matches the catalog; other readings are off by orders of magnitude.
    """
    m = np.load(EXTERNAL / "gear1_m595.npy")  # 0.5 degrees latitude x 2 degrees longitude, sum of 100 fine cells
    lat, lon = np.meshgrid(np.arange(-89.75, 90, 0.5), np.arange(-179, 180, 2.0), indexing="ij")
    fine_m2 = (6.371e6 * np.radians(0.1)) ** 2 * np.cos(np.radians(lat))
    return np.bincount(grid.index(lat.ravel(), lon.ravel()), (m * fine_m2).ravel(), grid.n)
