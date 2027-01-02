"""Cut simulations into records: the data one researcher would have.

The choices made here are fixed in docs/research_plan.md, section 3.9.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import xarray as xr

# Each value belongs to a winter, named after its January. Months count from that January.
SEASONS = {
    "summer": range(-6, -3),
    "autumn": range(-3, 0),
    "winter": range(0, 3),
    "half-year": range(-3, 3),
    **{f"month {m}": range(m, m + 1) for m in range(-5, 0)},  # August to December.
}
COLUMN = {name: i for i, name in enumerate(SEASONS)}
MONTHS = [COLUMN[f"month {m}"] for m in range(-5, 0)]
INDICES = ("nino34", "amv", "nao", "gmst")  # In cross records, these come from one simulation.
LAST_WINTER = 2014
TREATMENTS = (
    "none",
    "trend",
    "global temperature",
    "global temperature without El Nino",
    "ideal",
)


class Record(NamedTuple):
    winters: int  # Per simulation.
    last: int
    simulations: int
    draws: int  # For cross records, and for records that join simulations.


RECORDS = {
    "45": Record(45, 2014, 1, 500),
    "45 early": Record(45, 1969, 1, 500),
    "75": Record(75, 2014, 1, 500),
    "150": Record(75, 2014, 2, 100),
    "300": Record(75, 2014, 4, 100),
    "600": Record(75, 2014, 8, 100),
    "1500": Record(75, 2014, 20, 40),
}


@dataclass
class Simulations:
    """values: (run, variable, winter, season), the last winter being LAST_WINTER."""

    values: np.ndarray
    forced: np.ndarray  # The same without `run`: average of the free-running simulations.
    variables: list[str]


def seasonal(series: xr.Dataset, last: int = LAST_WINTER) -> tuple[np.ndarray, list[str]]:
    """Seasonal means (run, variable, winter, season) of the indices, pressure and ice areas."""
    names = [*INDICES, "npi"]
    monthly = np.stack([series[name].transpose("run", "time").values for name in names], axis=1)
    ice = series.ice_area.transpose("run", "region", "time").values
    monthly = np.concatenate([monthly, ice], axis=1)
    if series.time.dt.month.values[0] != 1 or series.time.dt.year.values[-1] != last:
        raise ValueError(f"Series must run from a January to December {last}")
    january = np.arange(12, monthly.shape[-1], 12)
    means = [monthly[..., january[:, None] + np.array(m)].mean(-1) for m in SEASONS.values()]
    return np.stack(means, axis=-1), [*names, *series.region.values.tolist()]


def choose(kind: str, record: Record, runs: int, rng: np.random.Generator) -> tuple:
    """Simulations (draw, position) that supply the indices, and those that supply the rest."""
    size = record.simulations
    if kind != "cross" and size == 1:
        first = np.arange(runs)[:, None]
        return first, first
    orders = np.array([rng.permutation(runs) for _ in range(record.draws)])
    if kind != "cross":
        return orders[:, :size], orders[:, :size]
    # Shifting the same order never pairs a simulation with itself.
    shifts = rng.integers(1, runs, record.draws)
    others = np.array([np.roll(o, s) for o, s in zip(orders, shifts, strict=True)])
    return orders[:, :size], others[:, :size]


def without(driver: np.ndarray, series: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Remove from `series` its part explained by `driver`, both (row, season).

    The regression also contains a trend, so a shared warming is not credited to the driver.
    """
    out = series.copy()
    for season in range(series.shape[1]):
        design = np.column_stack([driver[:, season], time])
        weight = np.linalg.lstsq(design, series[:, season], rcond=None)[0][0]
        out[:, season] -= weight * driver[:, season]
    return out


def cut(data: Simulations, record: Record, treatment: str, index_runs, other_runs) -> np.ndarray:
    """One record: (variable, row, season). Rows run through the winters of each simulation."""
    end = data.values.shape[2] - (LAST_WINTER - record.last)
    winters = slice(end - record.winters, end)
    source = np.where(np.isin(data.variables, INDICES)[:, None], index_runs, other_runs)
    variable = np.arange(len(data.variables))[:, None]
    values = data.values[source, variable, winters]  # (variable, simulation, winter, season)
    if treatment == "ideal":
        values = values - data.forced[:, None, winters]
    years = np.arange(record.winters) - (record.winters - 1) / 2
    if treatment == "trend":
        values = values - values.mean(2, keepdims=True)
        slope = np.einsum("vswc,w->vsc", values, years) / (years @ years)
        values = values - slope[:, :, None] * years[:, None]
    rows = values.reshape(len(values), -1, values.shape[-1])
    rows = rows - rows.mean(1, keepdims=True)
    if treatment.startswith("global temperature"):
        world = rows[data.variables.index("gmst")]
        if treatment.endswith("without El Nino"):
            time = np.tile(years, record.simulations)
            world = without(rows[data.variables.index("nino34")], world, time)
        slope = np.einsum("vrc,rc->vc", rows, world) / (world**2).sum(0)
        rows = rows - slope[:, None] * world
    return rows
