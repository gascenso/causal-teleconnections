import numpy as np
import pytest
from scipy import stats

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
    assert methods.transfer_entropy(x, y, z)[0] == pytest.approx(0.3408880188210076)
    for series in (x, y, z):  # Tied values, as in cells that are always frozen.
        series[10:25] = 0
    assert methods.transfer_entropy(x, y, z)[0] == pytest.approx(0.2489893465534797)


def test_transfer_entropy_finds_a_link_that_correlation_misses():
    rng = np.random.default_rng(0)
    x, past, noise = rng.standard_normal((3, 200, 1))
    y = x**2 + 0.5 * past + 0.5 * noise
    assert methods.transfer_entropy(x, y, past, 200, rng)[1] < 0.01
    assert methods.granger(x[:, 0], y[:, 0], past)[1] > 0.05


def test_transfer_entropy_false_alarms_match_the_threshold():
    rng = np.random.default_rng(1)
    draws = rng.standard_normal((400, 3, 45, 1))
    p = [methods.transfer_entropy(x, y, z, 99, rng)[1] for x, y, z in draws]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.03)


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
    forward, p = methods.information_flow(x[:-1], y[:-1], y[1:])
    assert abs(forward) > 0.05 and p < 1e-6
    assert abs(methods.information_flow(y[:-1], x[:-1], x[1:])[0]) < 0.005


def test_information_flow_matches_the_published_formula():
    x, y = one_way_pair(300, 0.5)
    c = np.cov(np.vstack([y[:-1], x[:-1], np.diff(y)]))
    (yy, yx, yd), (_, xx, xd) = c[0], c[1]
    expected = (yy * yx * xd - yx**2 * yd) / (yy**2 * xx - yy * yx**2)
    assert methods.information_flow(x[:-1], y[:-1], y[1:])[0] == pytest.approx(expected)


def test_information_flow_and_granger_are_the_same_test():
    # Their test statistics differ only by the error's degrees of freedom: n against n - 3.
    x, y = one_way_pair(60, 0.1)
    n = len(x) - 1
    flow = stats.norm.isf(methods.information_flow(x[:-1], y[:-1], y[1:])[1] / 2)
    granger = stats.t.isf(methods.granger(x[:-1], y[1:], y[:-1, None])[1] / 2, n - 3)
    assert flow == pytest.approx(granger * np.sqrt(n / (n - 3)))


def test_cross_mapping_recovers_the_driver():
    x, y = np.full(400, 0.4), np.full(400, 0.2)
    for t in range(399):  # Coupled logistic maps: x drives y.
        x[t + 1] = x[t] * (3.8 - 3.8 * x[t])
        y[t + 1] = y[t] * (3.5 - 3.5 * y[t] - 0.1 * x[t])
    copies = methods.phase_surrogates(x, 99, np.random.default_rng(0))[:, 1:]
    forward, p = methods.cross_mapping(x[1:], np.column_stack([y[:-1], y[1:]]), copies)
    backward, _ = methods.cross_mapping(y[1:], np.column_stack([x[:-1], x[1:]]))
    assert forward > 0.8 and p == pytest.approx(0.01)
    assert forward > backward + 0.2


def test_network_separates_a_direct_link_from_a_shared_driver():
    rng = np.random.default_rng(3)
    seasons = rng.standard_normal((400, 3, 3))  # winter, season, variable
    seasons[:, 2, 1] += 0.8 * seasons[:, 1, 0]
    seasons[:, 2, 2] += 0.8 * seasons[:, 1, 0]
    seasons[:, 2, 1] += seasons[:, 2, 0]  # A link within winter, whose direction is hidden
    (strength, p), (_, linked) = methods.causal_network(seasons)
    assert p[0, 1] < 1e-6 and p[0, 2] < 1e-6 and strength[0, 2] > 0.3
    assert min(p[1, 2], p[2, 1], p[1, 0]) > 0.01
    assert linked[1, 2] > 0.01 and linked[0, 1] < 1e-6 and linked[1, 0] < 1e-6


@pytest.mark.parametrize("n", [74, 75])
def test_surrogates_keep_mean_and_spectrum(n):
    rng = np.random.default_rng(1)
    series = np.cumsum(rng.standard_normal(n))
    copies = methods.phase_surrogates(series, 20, rng)
    assert copies.shape == (20, n)
    expected = np.abs(np.fft.rfft(series))
    assert np.abs(np.fft.rfft(copies, axis=1)) == pytest.approx(np.tile(expected, (20, 1)))
