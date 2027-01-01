"""Tests of a link from one series to another. Each returns the strength and a p-value.

Rows are winters. A record may join several simulations, so every function takes values that
were already paired within a simulation and never looks at neighbouring rows.
"""

import contextlib
import io
import warnings

import numpy as np
from numba import njit
from scipy import stats
from scipy.special import digamma

NEIGHBOURS = 8  # Transfer entropy, as in the earlier manuscript.
BLOCK = 32  # Rows handled at once. Affects speed only.


def granger(source, target, condition=None) -> tuple[float, float]:
    """Partial correlation of source and target given `condition` (n, variables).

    With an earlier source and the target's own past in `condition`, this is the linear
    Granger test. Without `condition` it is the ordinary correlation test.
    """
    n = len(source)
    design = np.ones((n, 1)) if condition is None else np.column_stack([np.ones(n), condition])
    basis, _ = np.linalg.qr(design)
    x = source - basis @ (basis.T @ source)
    y = target - basis @ (basis.T @ target)
    r = x @ y / np.sqrt((x @ x) * (y @ y))
    freedom = n - design.shape[1] - 1
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(freedom / (1 - r**2)), freedom)


def information_flow(source, target, later_target) -> tuple[float, float]:
    """Liang (2014) information flow in nats per step, with its maximum-likelihood error."""
    x, y = source - source.mean(), target - target.mean()
    change = later_target - target
    design = np.column_stack([y, x])
    inverse = np.linalg.inv(design.T @ design)
    weights = inverse @ (design.T @ (change - change.mean()))
    rest = change - change.mean() - design @ weights
    error = np.sqrt((rest @ rest) / len(x) * inverse[1, 1])
    flow = weights[1] * (x @ y) / (y @ y)
    return flow, 2 * stats.norm.sf(abs(weights[1] / error))


def transfer_entropy(source, target, condition, shuffles: int = 0, rng=None) -> tuple:
    """Conditional mutual information I(source; target | condition) in nats.

    Inputs have shape (n, dimensions). Nearest-neighbour estimate, as in the earlier
    manuscript: I(source, condition; target) - I(condition; target). It can be negative.
    The p-value compares it with records in which the rows of `source` are shuffled.
    """
    source, n = np.asarray(source, float), len(source)
    table = digamma(np.maximum(np.arange(n + 1), 1))
    given, to_target = (_distances(np.asarray(a, float)) for a in (condition, target))
    order = np.arange(n)
    orders = np.array([order, *(rng.permutation(n) for _ in range(shuffles))])
    joint = _joint_information(source, given, to_target, orders, NEIGHBOURS, table)
    alone = _joint_information(np.zeros((n, 1)), given, to_target, orders[:1], NEIGHBOURS, table)
    return joint[0] - alone[0], _share_above(joint)


@njit(cache=True)
def _distances(points):
    n = len(points)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for a, b in zip(points[i], points[j]):  # noqa: B905 (numba has no strict)
                out[i, j] = max(out[i, j], abs(a - b))
    return out


@njit(cache=True)
def _joint_information(source, given, to_target, orders, k, table):
    """I(source, given; target) for each reordering of the rows of `source`."""
    n, dimensions = source.shape
    total = np.zeros(len(orders))
    near, joint, smallest = np.zeros(n), np.zeros(n), np.zeros(k + 1)
    # Going through the rows in blocks keeps the two large tables in the processor's cache.
    for start in range(0, n, BLOCK):
        for o, order in enumerate(orders):
            moved = np.ascontiguousarray(source[order].T)
            for i in range(start, min(start + BLOCK, n)):
                near[:] = given[i]
                for d in range(dimensions):
                    row, here = moved[d], moved[d, i]
                    for j in range(n):
                        near[j] = max(near[j], abs(row[j] - here))
                target = to_target[i]
                for j in range(n):
                    joint[j] = max(near[j], target[j])
                radius = max(_kth_smallest(joint, smallest) - 1e-15, 1e-15)
                nx = ny = inside = 0
                for j in range(n):
                    nx += near[j] <= radius
                    ny += target[j] <= radius
                    inside += joint[j] <= radius
                # Ties at distance zero count as one neighbourhood.
                total[o] += table[k if radius > 1e-15 else inside] - table[nx] - table[ny]
    return total / n + np.log(n)


@njit(cache=True)
def _kth_smallest(values, smallest):
    """The largest of the len(smallest) smallest values. `smallest` is working space."""
    last = len(smallest) - 1
    smallest[:] = np.inf
    for value in values:
        if value < smallest[last]:
            place = last
            while place > 0 and smallest[place - 1] > value:
                smallest[place] = smallest[place - 1]
                place -= 1
            smallest[place] = value
    return smallest[last]


def cross_mapping(source, history, surrogates=None) -> tuple:
    """Convergent cross mapping: correlation of source with its estimate from target's history.

    history: (n, embedding dimension). High skill suggests that source influences target,
    because the target then carries a trace of it. The p-value compares the skill with that of
    `surrogates` (count, n) of the source.
    """
    near, weights = _neighbours(np.asarray(history, float))
    copies = source[None] if surrogates is None else np.vstack([source, surrogates])
    estimate = (copies[:, near] * weights).sum(-1)
    a, b = (v - v.mean(1, keepdims=True) for v in (estimate, copies))
    skill = (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))
    return skill[0], _share_above(skill)


@njit(cache=True)
def _neighbours(points):
    """The (dimension + 1) nearest other rows of each row, and their weights."""
    n, count = len(points), points.shape[1] + 1
    near, weights = np.zeros((n, count), np.int64), np.zeros((n, count))
    for i in range(n):
        gap = np.sqrt(((points - points[i]) ** 2).sum(1))
        gap[i] = np.inf
        near[i] = np.argsort(gap)[:count]
        weight = np.exp(-gap[near[i]] / max(gap[near[i, 0]], 1e-12))
        weights[i] = weight / weight.sum()
    return near, weights


def _share_above(values) -> float:
    """p-value of the first value against the others; NaN if there are none."""
    return np.nan if len(values) == 1 else ((values[1:] >= values[0]).sum() + 1) / len(values)


def phase_surrogates(series, count: int, rng: np.random.Generator) -> np.ndarray:
    """Random series (count, n) with the mean and power spectrum of `series`."""
    n = len(series)
    spectrum = np.fft.rfft(series)
    turn = np.exp(2j * np.pi * rng.random((count, len(spectrum))))
    turn[:, 0] = 1
    if n % 2 == 0:  # The highest frequency must stay real.
        turn[:, -1] = rng.choice([-1.0, 1.0], count)
    return np.fft.irfft(spectrum * turn, n, axis=1)


def causal_network(seasons, threshold: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """PCMCI+ on (winter, season, variable), seasons being summer, autumn and winter.

    Returns (2, from, to): strength and p-value of the arrows that end in winter and start in
    autumn or in the same winter. p is 1 where there is no arrow in that direction. The second
    result counts every link between the two, also those the method could not orient.
    """
    with contextlib.redirect_stdout(io.StringIO()):  # The import prints advice.
        from tigramite import data_processing
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmciplus import PCMCIplus

    winters, steps, variables = seasons.shape
    # Only winters are used as targets. Lags reach back to summer at most, so nothing is
    # compared across years or simulations.
    mask = np.ones(seasons.shape, bool)
    mask[:, -1] = False
    frame = data_processing.DataFrame(
        seasons.reshape(-1, variables), mask=mask.reshape(-1, variables)
    )
    network = PCMCIplus(frame, ParCorr(mask_type="y"), verbosity=0)
    with warnings.catch_warnings():  # It suggests longer lags; ours are fixed in the plan.
        warnings.filterwarnings("ignore", message=".*TG201")
        found = network.run_pcmciplus(tau_min=0, tau_max=1, pc_alpha=threshold)
    return tuple(_clearest(found, kept) for kept in (found["graph"] == "-->", found["graph"] != ""))


def _clearest(found: dict, kept: np.ndarray) -> np.ndarray:
    """Strength and p-value of the kept link with the smallest p over the lags (last axis)."""
    p = np.where(kept, found["p_matrix"], 1.0)
    best = p.argmin(-1)[..., None]
    return np.array([np.take_along_axis(a, best, -1)[..., 0] for a in (found["val_matrix"], p)])
