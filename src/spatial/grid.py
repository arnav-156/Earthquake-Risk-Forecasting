"""Geographic grids and distance-based aggregation of events onto cells."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

EARTH_KM = 6371.0


def unit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord(km: float) -> float:
    return 2 * np.sin(km / (2 * EARTH_KM))


def chord_to_km(c: np.ndarray) -> np.ndarray:
    return 2 * EARTH_KM * np.arcsin(np.clip(c / 2, 0, 1))


@dataclass(frozen=True)
class Grid:
    """Latitude bands of height `deg`, numbered south to north, then west to east.

    equal_area=False: every band has 360/deg cells, so area shrinks with cos(latitude).
    equal_area=True: longitude width grows towards the poles so cell area stays near constant.
    """
    deg: float
    equal_area: bool = False

    @cached_property
    def n_lon(self) -> np.ndarray:
        mid = np.arange(-90 + self.deg / 2, 90, self.deg)
        full = 360 / self.deg
        if not self.equal_area:
            return np.full(len(mid), round(full))
        return np.maximum(1, np.round(full * np.cos(np.radians(mid)))).astype(int)

    @cached_property
    def offset(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.n_lon)])

    @property
    def n(self) -> int:
        return int(self.offset[-1])

    @cached_property
    def row(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.n_lon)), self.n_lon)

    @cached_property
    def bounds(self) -> np.ndarray:
        """Columns lat0, lat1, lon0, lon1."""
        width = 360 / self.n_lon[self.row]
        col = np.arange(self.n) - self.offset[self.row]
        lat0, lon0 = -90 + self.row * self.deg, -180 + col * width
        return np.column_stack([lat0, lat0 + self.deg, lon0, lon0 + width])

    @property
    def lat(self) -> np.ndarray:
        return self.bounds[:, :2].mean(1)

    @property
    def lon(self) -> np.ndarray:
        return self.bounds[:, 2:].mean(1)

    @cached_property
    def area_km2(self) -> np.ndarray:
        b = np.radians(self.bounds)
        return EARTH_KM**2 * (b[:, 3] - b[:, 2]) * (np.sin(b[:, 1]) - np.sin(b[:, 0]))

    def index(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Cell of each point. Lower/left edges are inclusive; 180 E wraps to 180 W."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        r = np.clip(((lat + 90) / self.deg).astype(int), 0, len(self.n_lon) - 1)
        n = self.n_lon[r]
        c = np.floor(((lon + 180) % 360) / 360 * n).astype(int)
        return self.offset[r] + np.minimum(c, n - 1)

    @cached_property
    def adjacency(self) -> sp.csr_matrix:
        """Cells sharing an edge or corner, excluding the cell itself; wraps in longitude."""
        i_all, j_all = [], []
        b = self.bounds
        for dr in (-1, 0, 1):
            q = self.row + dr
            ok = (q >= 0) & (q < len(self.n_lon))
            i = np.flatnonzero(ok)
            n = self.n_lon[q[i]]
            lo = np.floor((b[i, 2] + 180) / 360 * n - 1e-6).astype(int)
            hi = np.floor((b[i, 3] + 180) / 360 * n + 1e-6).astype(int)
            for k in range(int((hi - lo).max()) + 1):
                m = lo + k <= hi
                i_all.append(i[m])
                j_all.append(self.offset[q[i][m]] + (lo[m] + k) % n[m])
        i, j = np.concatenate(i_all), np.concatenate(j_all)
        keep = i != j
        a = sp.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(self.n, self.n))
        a.data[:] = 1.0
        return a


def counts_by_window(cell: np.ndarray, window: np.ndarray, n_cells: int, n_windows: int) -> np.ndarray:
    return np.bincount(cell * n_windows + window, minlength=n_cells * n_windows).reshape(n_cells, n_windows).astype(np.float32)


def within_radius(grid: Grid, lat: np.ndarray, lon: np.ndarray, km: float) -> sp.csr_matrix:
    """Sparse [cell x event] indicator: event lies within `km` of the cell centre."""
    tree = cKDTree(unit(grid.lat, grid.lon))
    hits = tree.query_ball_point(unit(lat, lon), chord(km), workers=-1)
    size = np.fromiter(map(len, hits), int, len(hits))
    rows = np.concatenate([np.asarray(h, int) for h in hits]) if len(hits) else np.empty(0, int)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.repeat(np.arange(len(hits)), size))),
                         shape=(grid.n, len(hits)))


def kernel_matrices(grid: Grid, lat: np.ndarray, lon: np.ndarray, hs: tuple[float, ...],
                    cutoff_km: float = 1000.0, sub_deg: float = 0.5) -> list[sp.csr_matrix]:
    """One [cell x event] matrix per bandwidth: probability mass each event spreads into each cell.

    Isotropic power-law kernel (d^2 + h^2)^-1.5, evaluated on a sub_deg lattice weighted by area
    and normalised so that every event contributes exactly one expected event in total.
    """
    la = np.arange(-90 + sub_deg / 2, 90, sub_deg)
    lo = np.arange(-180 + sub_deg / 2, 180, sub_deg)
    plat, plon = (a.ravel() for a in np.meshgrid(la, lo, indexing="ij"))
    weight, pcell = np.cos(np.radians(plat)), grid.index(plat, plon)
    tree = cKDTree(unit(plat, plon))
    parts: list[list[sp.csr_matrix]] = [[] for _ in hs]
    for s in range(0, len(lat), 1000):
        pts = unit(lat[s:s + 1000], lon[s:s + 1000])
        hits = tree.query_ball_point(pts, chord(cutoff_km), workers=-1)
        size = np.fromiter(map(len, hits), int, len(hits))
        p = np.concatenate([np.asarray(h, int) for h in hits])
        e = np.repeat(np.arange(len(hits)), size)
        d2 = chord_to_km(np.linalg.norm(tree.data[p] - pts[e], axis=1)) ** 2
        for k, h in enumerate(hs):
            v = weight[p] * (d2 + h * h) ** -1.5
            v /= np.bincount(e, v)[e]
            parts[k].append(sp.csr_matrix((v, (pcell[p], e)), shape=(grid.n, len(hits)), dtype=np.float32))
    return [sp.hstack(m, format="csr") for m in parts]
