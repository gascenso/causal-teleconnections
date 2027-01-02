import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import failures
from teleconn.records import RECORDS, Simulations, cut
from teleconn.regions import NAMES


def test_expected_false_alarms_match_slow_series():
    assert failures.expected_false_alarms(0, 0, 75) == pytest.approx(0.05, abs=0.002)
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((2, 4000, 575))
    for year in range(1, 575):
        x[:, year] += 0.7 * x[:, year - 1]
        y[:, year] += 0.6 * y[:, year - 1]
    x, y = (v[:, -75:] - v[:, -75:].mean(1, keepdims=True) for v in (x, y))
    r = (x * y).sum(1) / np.sqrt((x**2).sum(1) * (y**2).sum(1))
    false = np.mean(np.abs(r) * np.sqrt(73 / (1 - r**2)) > 1.993)
    assert failures.expected_false_alarms(0.7, 0.6, 75) == pytest.approx(false, abs=0.025)


def test_replacing_the_control_by_itself_changes_nothing():
    values = np.random.default_rng(0).standard_normal((3, 5, 94, 9))
    data = Simulations(values, values.mean(0), ["nino34", "amv", "nao", "gmst", "Bering"])
    runs = np.array([0]), np.array([1])
    raw = cut(data, RECORDS["45"], "none", *runs)
    rows, changed = failures.control_for(values[0, 3, -45:], raw, 3)
    np.testing.assert_allclose(changed, raw, atol=1e-12)
    usual = cut(data, RECORDS["45"], "global temperature", *runs)
    np.testing.assert_allclose(rows, usual, atol=1e-12)


@pytest.fixture
def folder(tmp_path):
    """Simulations in which El Nino drives pressure one month later, across the new year too."""
    rng, runs = np.random.default_rng(0), 4
    time = pd.date_range("1920-01", "2014-12", freq="MS")
    dims = ("run", "time")
    nino = rng.standard_normal((runs, len(time)))
    noise = {name: (dims, rng.standard_normal(nino.shape)) for name in ("amv", "gmst", "nao")}
    free = xr.Dataset(
        noise
        | {
            "nino34": (dims, nino),
            "npi": (dims, np.roll(nino, 1, axis=1) + 0.1 * rng.standard_normal(nino.shape)),
            "ice_area": ((*dims, "region"), rng.standard_normal((*nino.shape, len(NAMES)))),
            "ocean_area": ("region", np.ones(len(NAMES))),
        },
        {"time": time, "region": NAMES, "run": [f"r{i}" for i in range(runs)]},
    )
    (tmp_path / "series").mkdir()
    free.to_netcdf(tmp_path / "series" / "M_free.nc")
    return tmp_path


def test_monthly_data_look_one_month_ahead(folder):
    draws = [(0, np.array([2]), np.array([2]))]
    result = failures.monthly_links(folder, "M", "same", "trend", draws)[0]
    pairs = failures.links(failures.simulations(folder, "M")[2])
    forward, backward = pairs.index(("nino34", "npi")), pairs.index(("npi", "nino34"))
    assert (result[0, :, :2, forward] > 0.95).all()
    assert (np.abs(result[0, :, :2, backward]) < 0.3).all()
    assert result[1, 0, 2, forward] < 0.01


def test_monthly_rows_and_random_controls_have_the_expected_shape(folder):
    values, names = failures.monthly_values(folder, "M_free")
    assert values.shape[2:] == (94, 13)
    assert names[:5] == ["nino34", "amv", "nao", "gmst", "npi"]
    draws = [(i, np.array([i]), np.array([i])) for i in range(4)]
    p = failures.noisy_controls(folder, "M", "45", draws)
    assert p.shape == (4, 5, 5, 2)
    assert np.isfinite(p).all()


def test_slope_allows_for_a_common_cause():
    rng = np.random.default_rng(0)
    cause, a, b = rng.standard_normal((3, 30, 75))
    x, y = cause + a, cause + b
    assert failures.member_slope(x, y)[0] == pytest.approx(0.5, abs=0.06)
    mean, error, freedom = failures.member_slope(x, y, [cause])
    assert abs(mean) < 3 * error and freedom == 29


def test_sign_counts_only_for_methods_that_give_one():
    names, pairs = ["Granger", "transfer entropy, compact"], [("nino34", "npi")]
    result = np.zeros((4, 2, 2, 1))
    result[:, 0] = np.array([1, 1, -1, 1])[:, None, None]  # Strength. The true sign is negative.
    result[:, 1] = 0.01
    table = failures.hit_shares(result, np.array([-1]), names, pairs).set_index("method")
    assert table.right_sign.tolist() == [0.25, 1.0]
    assert table.share.tolist() == [1.0, 1.0]


def test_drop_summary_recognises_a_control_that_acts_like_noise():
    pairs = [("nino34", "Bering"), ("Bering", "nino34"), ("nino34", "npi")]
    drops = pd.DataFrame(pairs * 50, columns=["driver", "target"])
    drops["none"], drops["global_temperature"] = 0.4, [0.1, 0.2, 0.3] * 50
    drops[failures.SCRAMBLED] = 0.3
    table = failures.drop_summary(drops).set_index("links").reproduced
    assert table.round(3).to_dict() == {
        "index -> ice": 0.333,
        "ice -> index": 0.5,
        "El Nino -> pressure": 1.0,
    }
