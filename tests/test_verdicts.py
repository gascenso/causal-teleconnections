import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import observations, verdicts
from teleconn.regions import NAMES
from teleconn.trials import METHODS, links

MODELS = ("CESM2", "MIROC6")


def test_calibrated_threshold_gives_five_percent_false_alarms():
    rng = np.random.default_rng(0)
    honest, liberal = rng.random(2000), rng.random(2000) ** 2  # The second reports too often.
    limit = verdicts.calibrated_threshold([honest, liberal])
    false = np.mean([(v <= limit).mean() for v in (honest, liberal)])
    assert false == pytest.approx(0.05, abs=0.001)
    assert limit < 0.02
    # A method that hardly ever reports cannot be made to report absent links.
    silent = np.ones(1000)
    silent[:5] = 0.01
    assert verdicts.calibrated_threshold([silent]) == 0.01


def test_pairs_never_use_one_simulation_twice():
    rng = np.random.default_rng(0)
    assert len(verdicts.choose_pairs(6, rng)) == 30
    many = verdicts.choose_pairs(50, rng)
    assert len(set(many)) == 500 and all(a != b for a, b in many)


def test_claims_are_told_apart():
    assert verdicts.claim_of("nino34", "npi") == "control"
    assert verdicts.claim_of("Barents-Kara", "nao") == "A"
    assert verdicts.claim_of("nino34", "Bering") == "B"
    assert verdicts.claim_of("amv", "Whole Arctic") == "C"
    assert verdicts.claim_of("Okhotsk", "NAO next year") == "D"
    assert verdicts.claim_of("Bering", "nino34") == verdicts.claim_of("nao", "Bering") == ""


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Observed p-values of 0.03. Unrelated pairs fall below that in 3% or 30% of cases."""
    monkeypatch.setattr(verdicts, "ALL_MODELS", MODELS)
    (tmp_path / "real").mkdir()
    targets, size = ["npi", "Bering", "Barents-Kara"], 1000
    even = (np.arange(size) + 0.5) / size
    shape = (1, len(verdicts.REMOVED), 2, len(METHODS), len(links(targets)))
    later = (1, len(verdicts.REMOVED), 2, 2, 3)
    for name, kind, p in (
        ("observed", "same", np.array([0.03])),
        *((model, "same", even) for model in MODELS),
        ("CESM2", "cross", even),
        ("MIROC6", "cross", even / 10),
    ):
        tables = []
        for dims in (shape, later):
            table = np.ones((len(p), *dims[1:]))
            table[:, :, 1] = p.reshape(-1, 1, 1, 1)
            tables.append((table,))
        verdicts.save(tmp_path / "real" / f"{name}_{kind}_45.nc", targets, *tables)
    return tmp_path


def test_calibration_averages_the_models(outputs):
    table = verdicts.calibrate(outputs, "45")
    assert table.calibrated.round(3).unique().tolist() == [0.165]  # (0.03 + 0.30) / 2
    assert table.calibrated_low.round(3).unique().tolist() == [0.03]
    assert table.calibrated_high.round(3).unique().tolist() == [0.3]
    assert not table.found.any()
    summary = verdicts.verdicts(table)
    assert set(summary.claim) == {"control", "A", "B", "C", "D"}
    assert (summary.usual_with_curve == summary.methods).all()
    assert (summary.verdict == "not found").all()


def test_missing_months_take_their_neighbours_anomaly():
    season = np.tile(np.arange(12.0), 10)
    area = np.column_stack([season + 2, season])
    area[60:, 0] += 1  # A change in the middle.
    expected = area.copy()
    area[[25, 100, 101]] = np.nan
    filled = observations.fill_gaps(area)
    assert np.abs(filled - expected).max() < 0.11  # The calendar mean shifts a little.


def test_polar_cells_add_up_to_the_area_of_the_cap():
    x, y = np.meshgrid(np.arange(-3e6, 3e6, 25000), np.arange(-3e6, 3e6, 25000))
    stretch = (1 + np.sin(np.deg2rad(70))) * 6.371e6
    lat = 90 - 2 * np.rad2deg(np.arctan(np.hypot(x, y) / stretch))
    cap = observations.polar_cell_area(lat)[lat >= 65].sum()
    assert cap == pytest.approx(2 * np.pi * 6.371e6**2 * (1 - np.sin(np.deg2rad(65))), rel=0.005)


def test_scenario_years_continue_the_warming_of_all_simulations(tmp_path):
    # Simulation b is always one degree warmer, and only a has a scenario run.
    rising = xr.DataArray(
        np.arange(1284) / 120, {"time": pd.date_range("1920-01", periods=1284, freq="MS")}
    )
    free = xr.concat([rising, rising + 1], pd.Index(["a", "b"], name="run"))
    (tmp_path / "series").mkdir()
    for part, runs in (
        ("free", free.sel(time=slice(None, "2014"))),
        ("recent", free.sel(time=slice("2015", None), run=["a"])),
    ):
        xr.Dataset({"gmst": runs}).to_netcdf(tmp_path / "series" / f"M_{part}.nc")
    joined = verdicts.warming(tmp_path, "M")
    np.testing.assert_allclose(joined.values, rising.values + 0.5, atol=1e-9)


def test_observations_have_the_form_of_a_simulation(tmp_path):
    table = pd.DataFrame(1.0, observations.MONTHS, observations.INDICES)
    for ice in observations.ICE:
        table[[f"{ice} {name}" for name in NAMES]] = 2.0
    table.to_csv(tmp_path / "observations.csv", index_label="month")
    series = observations.load_observations(tmp_path, "satellite")
    values, names = verdicts.seasonal(series, 2026)
    assert values.shape == (1, 5 + len(NAMES), 47, 9)
    assert np.isfinite(values).all() and names[:4] == ["nino34", "amv", "nao", "gmst"]


def test_the_two_links_use_the_right_winters():
    rng = np.random.default_rng(0)
    names = ["nino34", "nao", "Barents-Kara", "Whole Arctic"]
    rows = rng.standard_normal((4, 45, 9))
    autumn, winter, half_year = verdicts.AUTUMN, verdicts.WINTER, verdicts.HALF_YEAR
    rows[1, :, winter] = rows[2, :, autumn]  # Ice sets the NAO of the same winter.
    rows[3, 1:, half_year] = -rows[0, :-1, half_year]  # El Nino sets the ice a year later.
    strength, p, winters = verdicts.link_strength(rows, names.index, verdicts.ICE_TO_NAO)
    assert strength == pytest.approx(1) and winters == 45
    strength, p, winters = verdicts.link_strength(rows, names.index, verdicts.NINO_TO_ICE)
    assert strength == pytest.approx(-1) and winters == 44
    cause = rows[2, :, autumn] + 0.1 * rng.standard_normal(45)
    rows[1, :, winter] = cause + rng.standard_normal(45)
    plain, *_ = verdicts.link_strength(rows, names.index, verdicts.ICE_TO_NAO)
    given, *_ = verdicts.link_strength(rows, names.index, verdicts.ICE_TO_NAO, extra=[cause])
    assert plain > 0.5 > abs(given)
