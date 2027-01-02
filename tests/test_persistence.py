import numpy as np
from scipy import stats

from teleconn.persistence import corrected_test


def red_noise(rng, memory, shape):
    out = rng.standard_normal(shape)
    for i in range(1, shape[-1]):
        out[..., i] = memory * out[..., i - 1] + np.sqrt(1 - memory**2) * out[..., i]
    return out


def test_correction_removes_most_false_alarms_of_slow_series():
    rng = np.random.default_rng(0)
    x, y = (red_noise(rng, 0.8, (4000, 75)) for _ in range(2))
    usual = np.mean([stats.pearsonr(a, b).pvalue < 0.05 for a, b in zip(x, y, strict=True)])
    assert usual > 0.3
    assert (corrected_test(x, y) < 0.05).mean() < 0.1


def test_correction_changes_little_without_persistence():
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((2, 4000, 75))
    assert abs((corrected_test(x, y) < 0.05).mean() - 0.05) < 0.015


def test_correction_keeps_a_strong_link():
    rng = np.random.default_rng(2)
    x = red_noise(rng, 0.8, (500, 75))
    assert (corrected_test(x, x + rng.standard_normal(x.shape)) < 0.05).mean() > 0.9
