import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import records
from teleconn.records import COLUMN, RECORDS, Record, Simulations, choose, cut, seasonal


def simulated(runs=6, years=95, change=lambda run, year, month, name: 0.0):
    """Monthly series whose values are set by a function of run, year, month and variable."""
    time = pd.date_range(f"{2015 - years}-01", periods=12 * years, freq="MS")
    run = np.arange(runs)[:, None]
    year, month = time.year.values, time.month.values
    names = [*records.INDICES, "npi"]
    flat = {n: (("run", "time"), change(run, year, month, n) + 0.0 * run * year) for n in names}
    ice = np.stack([change(run, year, month, "ice") + 0.0 * run * year] * 2, axis=1)
    flat["ice_area"] = (("run", "region", "time"), ice)
    return xr.Dataset(flat, {"time": time, "region": ["A", "B"]})


def test_seasons_belong_to_the_winter_of_their_january():
    values, names = seasonal(simulated(change=lambda run, year, month, name: year * 100 + month))
    assert names == ["nino34", "amv", "nao", "gmst", "npi", "A", "B"]
    assert values.shape[:3] == (6, 7, 94)
    last = values[0, 0, -1]
    assert last[COLUMN["winter"]] == 201402
    assert last[COLUMN["autumn"]] == 201311
    assert last[COLUMN["summer"]] == 201308
    assert last[COLUMN["month -1"]] == 201312 and last[COLUMN["month -5"]] == 201308


def test_cross_records_take_ice_and_pressure_from_another_simulation():
    values, names = seasonal(simulated(change=lambda run, year, month, name: run + year / 1e4))
    data = Simulations(values, values.mean(0), names)
    shape = Record(3, 2014, 2, 1)
    rows = cut(data, shape, "none", np.array([0, 1]), np.array([4, 2]))
    rows = rows[..., COLUMN["winter"]]
    assert rows.shape == (7, 6)
    steps = np.diff(rows[:, [0, 3]], axis=1)[:, 0]  # From the first simulation to the second.
    assert steps == pytest.approx([1, 1, 1, 1, -2, -2, -2])


def test_simulations_are_never_paired_with_themselves_in_cross_records():
    for record in RECORDS.values():
        first, second = choose("cross", record, 21, np.random.default_rng(0))
        assert first.shape == (record.draws, record.simulations)
        assert (first != second).all()
        assert all(len(set(row)) == len(row) for row in second.tolist())
    first, second = choose("same", RECORDS["45"], 21, np.random.default_rng(0))
    assert first is second and first.tolist() == [[i] for i in range(21)]


def test_early_record_ends_in_1969():
    values, names = seasonal(simulated(change=lambda run, year, month, name: year * 1.0))
    data = Simulations(values, values.mean(0) * 0 + 1900, names)
    shape = RECORDS["45 early"]
    assert (shape.last, shape.winters) == (1969, 45)
    marked = values[:, :, :, COLUMN["winter"]] == 1969
    data.values[marked] = 1e6  # Only the last row may show this winter.
    rows = cut(data, shape, "none", np.array([0]), np.array([0]))[0, :, COLUMN["winter"]]
    assert len(rows) == 45 and rows.argmax() == 44


@pytest.mark.parametrize("treatment", records.TREATMENTS[1:])
def test_treatments_remove_a_shared_warming(treatment):
    rng = np.random.default_rng(0)
    values, names = seasonal(simulated())
    warming = np.linspace(0, 10, values.shape[2])[:, None]
    values = values + warming + 0.1 * rng.standard_normal(values.shape)
    data = Simulations(values, values.mean(0), names)
    runs = np.array([0, 1]), np.array([2, 3])
    before, after = (cut(data, RECORDS["150"], t, *runs)[0].std(0) for t in ("none", treatment))
    assert (before > 2).all() and (after < 0.3).all()


def test_global_temperature_brings_el_nino_into_the_ice_unless_it_is_removed_first():
    rng = np.random.default_rng(0)
    values, names = seasonal(simulated())
    warming = np.linspace(0, 1, values.shape[2])[:, None]
    values = values + 0.01 * rng.standard_normal(values.shape)
    el_nino = rng.standard_normal((len(values), values.shape[2], 1))
    values[:, names.index("nino34")] += el_nino
    values[:, names.index("gmst")] += warming + 0.1 * el_nino
    values[:, names.index("A")] -= warming
    data = Simulations(values, values.mean(0), names)
    link = {}
    for treatment in records.TREATMENTS[2:4]:
        rows = cut(data, RECORDS["75"], treatment, np.array([0]), np.array([1]))
        pair = rows[[names.index("nino34"), names.index("A")]][..., COLUMN["winter"]]
        link[treatment] = np.corrcoef(pair)[0, 1]
    assert link["global temperature"] > 0.5
    assert abs(link["global temperature without El Nino"]) < 0.3
