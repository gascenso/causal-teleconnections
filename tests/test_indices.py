import numpy as np
import pytest
import xarray as xr

from teleconn.ensembles import EARTH_RADIUS, regular_cell_area
from teleconn.indices import box_mean, climate_indices

LAT = np.linspace(-90, 90, 91)


def grid(lon, values=None):
    values = np.ones((LAT.size, lon.size)) if values is None else values
    return xr.DataArray(values, dims=("lat", "lon"), coords={"lat": LAT, "lon": lon})


def test_global_mean_weights_by_area():
    lon = np.arange(0, 360, 2.0)
    field = grid(lon, np.repeat(np.sin(np.deg2rad(LAT))[:, None] ** 2, lon.size, axis=1))
    assert float(box_mean(field)) == pytest.approx(1 / 3, abs=1e-3)


def test_boxes_do_not_depend_on_the_longitude_convention():
    east = np.arange(0, 360, 2.0)
    both = np.arange(-180, 180, 2.0)
    for box in ("nino34", "iceland"):
        a = box_mean(grid(east, np.tile(np.cos(np.deg2rad(east)), (LAT.size, 1))), box)
        b = box_mean(grid(both, np.tile(np.cos(np.deg2rad(both)), (LAT.size, 1))), box)
        assert float(a) == pytest.approx(float(b))


def test_index_signs_and_ocean_mask():
    lon = np.arange(0, 360, 2.0)
    low_iceland = grid(lon, np.where((LAT[:, None] > 50) & (lon > 0), 99000.0, 101000.0))
    land = grid(lon, np.where(lon > 320, 1.0, 0.0) * np.ones((LAT.size, 1)))
    ts = grid(lon, np.where(lon > 320, 400.0, 290.0) * np.ones((LAT.size, 1)))
    index = climate_indices(ts, land, low_iceland)
    assert float(index.nao) == pytest.approx(20)
    assert float(index.amv) == pytest.approx(290)


def test_cell_areas_cover_the_globe():
    lat = xr.DataArray(LAT, dims="lat")
    lon = xr.DataArray(np.arange(0, 360, 2.0), dims="lon")
    total = float(regular_cell_area(lat, lon).sum())
    assert total == pytest.approx(4 * np.pi * EARTH_RADIUS**2)
