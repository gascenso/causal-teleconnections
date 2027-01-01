import numpy as np
import pytest

from teleconn import methods


def one_way_pair(n, coupling, seed=0):
    """Linear system in which x drives y and not the reverse."""
    noise = np.random.default_rng(seed).standard_normal((2, n))
    x, y = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + noise[0, t]
        y[t] = 0.5 * y[t - 1] + coupling * x[t - 1] + noise[1, t]
    return x, y


def test_transfer_entropy_matches_the_manuscript_estimator():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((60, 2))
    z = rng.standard_normal((60, 1))
    y = x[:, :1] + 0.5 * z + 0.5 * rng.standard_normal((60, 1))
    assert methods.transfer_entropy(x, y, z) == pytest.approx(0.3408880188210076)
    for series in (x, y, z):  # Tied values, as in cells that are always frozen.
        series[10:25] = 0
    assert methods.transfer_entropy(x, y, z) == pytest.approx(0.2489893465534797)


def test_granger_finds_only_the_true_direction():
    x, y = one_way_pair(2000, 0.5)
    r, p = methods.granger(x[:-1], y[1:], y[:-1, None])
    assert r > 0.3 and p < 1e-6
    assert abs(methods.granger(y[:-1], x[1:], x[:-1, None])[0]) < 0.05


def test_granger_p_values_are_exact_without_persistence():
    # Persistent short series exceed 5% by nature (about 10% at lag-1 correlation 0.9, n=60).
    x, y = np.random.default_rng(0).standard_normal((2, 4000, 60))
    p = [methods.granger(a[:-1], b[1:], b[:-1, None])[1] for a, b in zip(x, y, strict=True)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.012)


def test_information_flow_is_one_way():
    x, y = one_way_pair(20000, 0.5)
    assert abs(methods.information_flow(x, y)) > 0.05
    assert abs(methods.information_flow(y, x)) < 0.005


def test_cross_mapping_recovers_the_driver():
    x, y = np.full(400, 0.4), np.full(400, 0.2)
    for t in range(399):  # Coupled logistic maps: x drives y.
        x[t + 1] = x[t] * (3.8 - 3.8 * x[t])
        y[t + 1] = y[t] * (3.5 - 3.5 * y[t] - 0.1 * x[t])
    driver = methods.cross_map_skill(x, y, 2)
    assert driver > 0.8
    assert driver > methods.cross_map_skill(y, x, 2) + 0.2


@pytest.mark.parametrize("n", [74, 75])
def test_surrogates_keep_mean_and_spectrum(n):
    rng = np.random.default_rng(1)
    series = np.cumsum(rng.standard_normal(n))
    copies = methods.phase_surrogates(series, 20, rng)
    assert copies.shape == (20, n)
    expected = np.abs(np.fft.rfft(series))
    assert np.abs(np.fft.rfft(copies, axis=1)) == pytest.approx(np.tile(expected, (20, 1)))
