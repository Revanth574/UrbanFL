"""Occupancy allocation: cell population shared by footprint area; cells, polygons, names."""

import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from src.planner import occupancy as O


def test_allocate_by_footprint_area_within_cells():
    pop = np.array([[100.0, 10.0], [0.0, 50.0]])
    t = Affine(1.0, 0, 0.0, 0, -1.0, 2.0)          # cell (row, col) covers x in [col, col+1], y in [1-row, 2-row]
    lon = np.array([0.2, 0.7, 1.5, 1.5, 5.0])
    lat = np.array([1.5, 1.5, 1.5, 0.5, 0.5])
    area = np.array([30.0, 10.0, 7.0, 3.0, 9.0])
    occ = O.allocate(pop, t, lon, lat, area)
    np.testing.assert_allclose(occ, [75.0, 25.0, 10.0, 50.0, 0.0])        # last point outside the grid
    assert O.cell_index(t, np.array([1.5]), np.array([0.5]), pop.shape)[0] == 3


def test_population_in_polygon_counts_cell_centres():
    pop = np.array([[1.0, 2.0], [3.0, 4.0]])
    t = Affine(1.0, 0, 0.0, 0, -1.0, 2.0)
    assert O.population_in(pop, t, box(0, 0, 2, 2)) == 10.0
    assert O.population_in(pop, t, box(0, 1, 1, 2)) == 1.0                # only the top-left cell centre


def test_names_and_tiles():
    assert O.kecamatan_name("Kecamatan Palu Barat") == "Palu Barat"
    assert O.GHS["palu-tsunami"][0] == "E2020" and O.GHS["hurricane-harvey"][0] == "E2015"
    assert all(p.startswith("/vsizip/") and p.endswith(".tif") for p in O.ghs_paths("palu-tsunami"))
