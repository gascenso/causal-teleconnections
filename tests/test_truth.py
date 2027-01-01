import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import truth
from teleconn.regions import NAMES, region_masks
from teleconn.series import read, reduce_run


def test_regions_do_not_overlap_and_contain_known_places():
    lat, lon = np.meshgrid(np.arange(45.5, 90), np.arange(0.5, 360), indexing="ij")
    masks = region_masks(lat, lon)
    assert masks[:-1].sum(0).max() == 1
    places = {
        "Barents-Kara": (75, 40),
        "Greenland-Nordic": (75, 350),
        "Baffin-Labrador": (72, 295),
        "Hudson Bay": (59, 275),
        "Bering": (60, 182),
        "Okhotsk": (55, 149),
        "Chukchi-Beaufort": (71, 210),
        "Laptev-East Siberian": (75, 150),
    }
    for name, (north, east) in places.items():
        assert masks[NAMES.index(name), int(north - 45), int(east)], name


def test_ice_area_ignores_blank_land_cells():
    lat, lon = np.array([[75.0, 75.0, 75.0]]), np.array([[40.0, 42.0, 200.0]])
    ice = np.array([[[0.5, np.nan, 1.0]], [[1.0, np.nan, 1.0]]])
    run = xr.Dataset(
        {
            "ice": (("time", "y", "x"), ice),
            "area": (("y", "x"), np.array([[1e12, np.nan, 2e12]])),
            "nino34": ("time", [0.0, 0.0]),
        },
        coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
    )
    area = reduce_run(run, region_masks(lat, lon)).ice_area
    assert area.sel(region="Barents-Kara").values.tolist() == [0.5, 1.0]
    assert area.sel(region="Whole Arctic").values.tolist() == [2.5, 3.0]


def test_files_are_joined_in_order_with_rebuilt_months(tmp_path):
    for start, values in ((1940, [3.0, 4.0]), (1930, [1.0, 2.0])):
        late = xr.Dataset({"x": ("time", values)}, {"time": [31.0, 59.0]})
        late.to_netcdf(tmp_path / f"x.{start}.nc")
    joined = read(list(tmp_path.glob("*.nc")), "x", "1930-01")
    assert joined.values.tolist() == [1, 2, 3, 4]
    assert str(joined.time.values[0])[:10] == "1930-01-01"


def test_seasons_pick_the_right_months():
    time = pd.date_range("1930-01", periods=36, freq="MS")
    month = xr.DataArray(time.month.values * 1.0, dims="time", coords={"time": time})
    assert truth.by_year(month, truth.OND).tolist() == [11, 11, 11]
    assert truth.by_year(month, truth.JFM).tolist() == [2, 2, 2]
    assert truth.by_year(month, truth.SEP).tolist() == [9, 9, 9]


def test_pacemaker_effect_is_recovered_with_honest_intervals():
    rng = np.random.default_rng(0)
    driver, covered, slopes = rng.standard_normal(84), [], []
    warming = np.linspace(0, 5, 84)
    for _ in range(600):
        # Persistent noise, and a warming signal known only through 32 other simulations.
        noise = rng.standard_normal((42, 1, 84))
        for year in range(1, 84):
            noise[..., year] += 0.6 * noise[..., year - 1]
        runs = warming + 0.3 * driver + noise[:10]
        slope = truth.pacemaker_slopes(runs, (warming + noise[10:]).mean(0), driver)
        mean, low, high, _ = truth.mean_interval(slope, 1 / 32)
        slopes.append(mean[0])
        covered.append(low[0] < 0.3 < high[0])
    assert np.mean(slopes) == pytest.approx(0.3, abs=0.01)
    assert np.mean(covered) == pytest.approx(0.95, abs=0.03)


def test_labels():
    low, high = np.array([0.2, -0.05, -0.3]), np.array([0.6, 0.06, 0.4])
    labels = truth.label(low, high, np.array([0.001, 0.8, 0.7]))
    assert labels.tolist() == ["present", "negligible", "undetermined"]
