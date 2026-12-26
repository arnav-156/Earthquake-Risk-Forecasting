import numpy as np
import pytest

from src.spatial.grid import EARTH_KM, Grid, kernel_matrices, within_radius

GRIDS = [Grid(5.0), Grid(2.0), Grid(2.0, equal_area=True)]


@pytest.mark.parametrize("g", GRIDS)
def test_cells_tile_the_sphere_and_index_inverts_centres(g):
    assert g.area_km2.sum() == pytest.approx(4 * np.pi * EARTH_KM**2, rel=1e-9)
    assert (g.index(g.lat, g.lon) == np.arange(g.n)).all()


def test_edges_poles_and_date_line():
    g = Grid(2.0)
    assert g.n == 16200
    assert g.index([0.0], [180.0]) == g.index([0.0], [-180.0])
    assert g.index([90.0], [0.0])[0] < g.n and g.index([-90.0], [-180.0])[0] == 0
    assert g.index([2.0], [0.0]) != g.index([1.999], [0.0])


def test_equal_area_is_nearly_equal():
    a = Grid(2.0, equal_area=True)
    inner = np.abs(a.lat) < 80
    assert a.area_km2[inner].max() / a.area_km2[inner].min() < 1.1
    u = Grid(2.0).area_km2
    assert u.max() / u.min() > 50


@pytest.mark.parametrize("g", GRIDS)
def test_adjacency_symmetric_and_wraps(g):
    a = g.adjacency
    assert (a != a.T).nnz == 0 and a.diagonal().sum() == 0
    assert a[g.index([1.0], [-179.9])[0], g.index([1.0], [179.9])[0]] == 1
    if not g.equal_area:
        i = g.index([1.0], [1.0])[0]
        assert a[i].sum() == 8


def test_kernel_conserves_events_and_decays():
    g = Grid(2.0)
    lat, lon = np.array([1.0, 71.0, -45.0]), np.array([1.0, 179.9, 10.0])
    for k in kernel_matrices(g, lat, lon, (25.0, 200.0)):
        assert np.asarray(k.sum(0)).ravel() == pytest.approx(np.ones(3), abs=1e-5)
        assert (k[:, 0].toarray().argmax()) == g.index([1.0], [1.0])[0]


def test_within_radius_matches_brute_force():
    from src.preprocessing.clean import haversine_km
    g = Grid(5.0)
    rng = np.random.default_rng(1)
    lat, lon = rng.uniform(-90, 90, 40), rng.uniform(-180, 180, 40)
    m = within_radius(g, lat, lon, 700).toarray()
    brute = haversine_km(g.lat[:, None], g.lon[:, None], lat[None], lon[None]) <= 700
    assert (m.astype(bool) == brute).all()
