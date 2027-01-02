import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import ice_removal
from teleconn.ice_removal import LESS, MORE, TODAY


def test_slope_is_recovered_with_honest_intervals_despite_batches():
    rng, covered, slopes = np.random.default_rng(0), [], []
    x = np.repeat([-3.5, 0.0, 1.6, -3.5, 0.0], 40)
    batch = np.repeat(["i1", "i2"], [120, 80])
    for _ in range(600):
        y = 0.2 * x + 4 * (batch == "i2") + 3 * rng.standard_normal(len(x))
        slope, error, freedom = ice_removal.fit(y, x, batch)
        result = ice_removal.interval(slope, error, freedom)
        slopes.append(slope)
        covered.append(result["low"] < 0.2 < result["high"])
    assert np.mean(slopes) == pytest.approx(0.2, abs=0.01)
    assert np.mean(covered) == pytest.approx(0.95, abs=0.03)


def test_justified_rate_matches_simulation():
    assert ice_removal.justified_rate(0.0, 45) == pytest.approx(0.05)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4000, 150))
    y = 0.2 * x + np.sqrt(1 - 0.2**2) * rng.standard_normal(x.shape)
    r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y, strict=True)])
    found = np.abs(r) * np.sqrt(148 / (1 - r**2)) > 1.976
    assert ice_removal.justified_rate(0.2, 150) == pytest.approx(found.mean(), abs=0.03)


def test_negligible_must_hold_on_both_scales():
    table = pd.DataFrame(
        {
            "driver": ["a", "a", "b", "b"],
            "scale": ["autumn", "winter"] * 2,
            "low": [-0.05, -0.05, -0.05, -0.15],
            "high": [0.05, 0.05, 0.05, 0.12],
            "p": [0.9, 0.9, 0.9, 0.9],
        }
    )
    labels = ice_removal.add_labels(table).label.tolist()
    assert labels == ["negligible", "negligible", "undetermined", "undetermined"]
    # An effect that is clear but tiny on one scale is still small on the other.
    table.loc[0, ["low", "high", "p"]] = [0.01, 0.05, 0.004]
    assert ice_removal.add_labels(table).label.tolist()[:2] == ["present", "negligible"]


def test_runs_are_read_from_the_right_months_and_boxes(tmp_path):
    lat, lon = np.arange(-89.0, 90, 2), np.arange(0.0, 360, 2)
    land = xr.DataArray(np.ones((90, 180)), dims=("lat", "lon"))
    months = np.array([4, 5, *range(6, 13), *range(1, 6)])  # April to the next May.
    azores = ((lat > 36) & (lat < 40))[:, None] & ((lon >= 332) & (lon <= 340))
    psl = 100000 + 100 * months[:, None, None] * azores
    grid = {"time": np.arange(14), "lat": lat, "lon": lon}
    path = tmp_path / "psl_Amon_CNRM-CM6-1_pdSST-futArcSIC_r7i2p1f2_gr_200204-200305.nc"
    xr.Dataset({"psl": (("time", "lat", "lon"), psl)}, grid).to_netcdf(path)
    row = ice_removal.read_run(path, land)
    assert (row["experiment"], row["run"]) == (LESS, "r7i2p1f2")
    assert row["nao"] == pytest.approx(2)  # January to March.
    assert row["nao_dec_feb"] == pytest.approx(5)  # Months 12, 1 and 2.
    warm = path.with_name(path.name.replace("psl_", "ts_"))
    ts = 250.0 + months[:, None, None] * (lat > 60)[:, None] * np.ones(180)
    xr.Dataset({"ts": (("time", "lat", "lon"), ts)}, grid).to_netcdf(warm)
    row = ice_removal.read_run(warm, land)
    assert row["arctic_land"] == pytest.approx(252)
    assert row["barents_kara"] == pytest.approx(252)


def test_sign_more_ice_raising_the_nao_is_positive():
    index = pd.MultiIndex.from_product([(TODAY, LESS, MORE), ("autumn", "winter")])
    ice = pd.DataFrame({"Whole Arctic": [9.0, 13.0, 5.5, 11.4, 10.6, 14.5]}, index)
    runs = pd.DataFrame({"experiment": np.repeat([TODAY, LESS, MORE], 50), "batch": "i1"})
    noise = np.random.default_rng(0).standard_normal(150)
    runs["nao"] = runs.experiment.map({TODAY: 0.0, LESS: -3.5, MORE: 1.6}) + 0.01 * noise
    slope, _, _ = ice_removal.slope_on_ice(runs, ice, "Whole Arctic", "autumn")
    assert slope == pytest.approx(1, abs=0.01)


def test_a_common_driver_fools_regression_until_it_is_controlled(tmp_path):
    rng = np.random.default_rng(0)
    runs, years = 30, 95
    time = pd.date_range("1920-01", periods=12 * years, freq="MS")
    autumn = np.repeat(rng.standard_normal((runs, years)), 12, axis=1)  # El Nino, by year.
    later = np.roll(autumn, 3, axis=1)  # Reaches the NAO the next winter.
    noise = rng.standard_normal((4, runs, 12 * years))
    ice = np.stack([autumn + noise[0], autumn + noise[1]], axis=1)
    dims = ("run", "time")
    free = xr.Dataset(
        {
            "ice_area": (("run", "region", "time"), ice),
            "nao": (dims, later + noise[2]),
            "nino34": (dims, autumn),
            "amv": (dims, noise[3]),
        },
        {"time": time, "region": ["Barents-Kara", "Whole Arctic"]},
    )
    (tmp_path / "series").mkdir()
    free.to_netcdf(tmp_path / "series" / "M_free.nc")
    table = ice_removal.regression(tmp_path, "M").set_index(["driver", "estimate"])
    for driver in ("Barents-Kara", "Whole Arctic"):
        assert table.effect[driver, "lagged regression"] > 0.3
        low, high = table.loc[(driver, "Granger, El Nino and Atlantic controlled"), ["low", "high"]]
        assert low < 0.03 and high > -0.03
