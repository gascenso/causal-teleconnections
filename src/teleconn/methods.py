"""Bivariate causal measures. Series are 1-D arrays with one value per time step.

PCMCI+ comes from the tigramite package.
"""

import numpy as np
from numba import njit
from scipy import stats
from scipy.special import digamma


def granger(source, target, condition) -> tuple[float, float]:
    """Partial correlation of source and target given `condition` (n, variables), and p-value.

    With an earlier source and the target's own past in `condition`, this is the linear
    Granger test.
    """
    design = np.column_stack([np.ones(len(source)), condition])
    basis, _ = np.linalg.qr(design)
    x = source - basis @ (basis.T @ source)
    y = target - basis @ (basis.T @ target)
    r = x @ y / np.sqrt((x @ x) * (y @ y))
    freedom = len(source) - design.shape[1] - 1
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(freedom / (1 - r**2)), freedom)


def transfer_entropy(source, target, condition, neighbours: int = 8) -> float:
    """Conditional mutual information I(source; target | condition) in nats.

    Inputs have shape (n, dimensions). Nearest-neighbour estimate, as in the earlier
    manuscript: I(source, condition; target) - I(condition; target). It can be negative.
    """
    table = digamma(np.maximum(np.arange(len(source) + 1), 1))
    given = _distances(np.asarray(condition, float))
    both = np.maximum(given, _distances(np.asarray(source, float)))
    to_target = _distances(np.asarray(target, float))
    joint = _mutual_information(both, to_target, neighbours, table)
    return joint - _mutual_information(given, to_target, neighbours, table)


@njit
def _distances(points):
    n = len(points)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            out[i, j] = np.abs(points[i] - points[j]).max()
    return out


@njit
def _mutual_information(dx, dy, k, table):
    n = len(dx)
    joint = np.maximum(dx, dy)
    total = 0.0
    for i in range(n):
        radius = max(np.sort(joint[i])[k] - 1e-15, 1e-15)
        # Ties at distance zero count as one neighbourhood.
        inside = k if radius > 1e-15 else (joint[i] <= radius).sum()
        nx, ny = (dx[i] <= radius).sum(), (dy[i] <= radius).sum()
        total += table[inside] + np.log(n) - table[nx] - table[ny]
    return total / n


def information_flow(source, target) -> float:
    """Liang (2014) information flow from source to target, in nats per time step."""
    change = np.diff(target)
    y, x = target[:-1], source[:-1]
    c = np.cov(np.vstack([y, x, change]))
    (yy, yx, yd), (_, xx, xd) = c[0], c[1]
    return (yy * yx * xd - yx**2 * yd) / (yy**2 * xx - yy * yx**2)


@njit
def cross_map_skill(source, effect, dimension: int = 4) -> float:
    """Convergent cross mapping: correlation of source with its estimate from effect's history.

    High skill suggests that source influences effect, because effect then carries a trace of it.
    """
    n = len(effect) - dimension + 1
    estimate = np.zeros(n)
    for i in range(n):
        gap = np.zeros(n)
        for lag in range(dimension):
            gap += (effect[i + lag] - effect[lag : n + lag]) ** 2
        gap = np.sqrt(gap)
        gap[i] = np.inf
        near = np.argsort(gap)[: dimension + 1]
        weight = np.exp(-gap[near] / max(gap[near[0]], 1e-12))
        estimate[i] = (weight * source[near + dimension - 1]).sum() / weight.sum()
    return np.corrcoef(estimate, source[dimension - 1 :])[0, 1]


def phase_surrogates(series, count: int, rng: np.random.Generator) -> np.ndarray:
    """Random series (count, n) with the mean and power spectrum of `series`."""
    n = len(series)
    spectrum = np.fft.rfft(series)
    turn = np.exp(2j * np.pi * rng.random((count, len(spectrum))))
    turn[:, 0] = 1
    if n % 2 == 0:  # The highest frequency must stay real.
        turn[:, -1] = rng.choice([-1.0, 1.0], count)
    return np.fft.irfft(spectrum * turn, n, axis=1)
