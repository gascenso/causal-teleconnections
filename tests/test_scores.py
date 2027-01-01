import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teleconn import scores, trials
from teleconn.records import TREATMENTS

LINKS = [("nino34", "npi"), ("nino34", "Bering"), ("npi", "nino34"), ("Bering", "nino34")]


def write(folder, kind, p, strength, index_runs, other_runs):
    """One trial file in which every method gives the same answer."""
    shape = (len(p), len(TREATMENTS), 2, len(trials.METHODS), len(LINKS))
    result = np.zeros(shape, "float32")
    result[:, :, 0], result[:, :, 1] = strength, p[:, None, None, :]
    (folder / "trials").mkdir(exist_ok=True)
    path = folder / "trials" / f"M_{kind}_45.nc"
    trials.save(path, result, LINKS, index_runs[:, None], other_runs[:, None])


def test_hits_need_the_right_sign_when_the_method_gives_one(tmp_path):
    runs = np.arange(10)
    p = np.full((10, 4), 0.5)
    p[:6, :2] = 0.01  # Both links reported in 6 of 10 records, always positive.
    write(tmp_path, "same", p, 1.0, runs, runs)
    q = np.full((10, 4), 0.5)
    q[:2, :2] = 0.01
    write(tmp_path, "cross", q, 1.0, runs, np.roll(runs, 1))
    truth = pd.DataFrame(
        {"driver": "nino34", "target": ["npi", "Bering"], "effect": [-0.4, 0.2], "label": "present"}
    )
    table = scores.recovery(tmp_path, "M", "45", 10, truth)
    assert len(table) == 2 * len(TREATMENTS) * len(trials.METHODS)
    table = table[table.treatment == "none"].set_index(["method", "target"])
    assert table.hit["Granger", "Bering"] == pytest.approx(0.6)
    assert table.hit["Granger", "npi"] == 0
    assert table.wrong_sign["Granger", "npi"] == pytest.approx(0.6)
    assert table.hit["cross mapping", "npi"] == pytest.approx(0.6)
    assert np.isnan(table.wrong_sign["cross mapping", "npi"])
    assert table.informativeness["Granger", "Bering"] == pytest.approx(3)


def test_links_are_averaged_by_group(tmp_path):
    runs = np.arange(10)
    p = np.full((10, 4), 0.5)
    p[:5, 3] = 0.01
    write(tmp_path, "imposed", p, 1.0, runs, runs)
    table = scores.group_rates(tmp_path, "M", "imposed", "45", 10)
    mean = table.groupby("group").rate.mean()
    assert mean["ice -> El Nino"] == pytest.approx(0.5) and mean["pressure -> El Nino"] == 0


def test_intervals_cover_the_truth_when_pairs_share_simulations():
    rng, covered = np.random.default_rng(0), []
    for _ in range(200):
        first = rng.integers(0, 40, 400)
        second = (first + rng.integers(1, 40, 400)) % 40
        a, b = rng.standard_normal((2, 40))
        hits = (a[first] + b[second] > 0)[:, None]  # True in half of all cases.
        runs = {"index_run": first[:, None], "other_run": second[:, None]}
        pairs = xr.Dataset({k: (("draw", "position"), v) for k, v in runs.items()})
        _, low, high = scores.rates(hits, pairs, "cross", 40)
        covered.append(low[0] < 0.5 < high[0])
    assert np.mean(covered) == pytest.approx(0.95, abs=0.06)


def test_years_needed_interpolates_on_a_logarithmic_axis():
    table = pd.DataFrame({"record": ["600", "45 early", "150", "300"], "hit": [1.0, 1, 0.6, 1.0]})
    assert scores.years_needed(table) == pytest.approx(150 * 2**0.5)
    assert scores.years_needed(table[table.record == "150"]) == np.inf
