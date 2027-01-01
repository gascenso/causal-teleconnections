"""Experiment 2: what do the intervention experiments say the true effects are?

The choices made here are fixed in docs/research_plan.md, "Step 1 is a go/no-go test".
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from teleconn.regions import WHOLE_ARCTIC

OND, JFM, SEP = slice(9, 12), slice(0, 3), slice(8, 9)
SEASONS = {"winter": JFM, "September": SEP}
NEGLIGIBLE = 0.1  # Standard deviations of ice per standard deviation of the driver.
MINIMUM_VARIABILITY = 0.01  # Fraction of a region's ocean area.


def by_year(monthly: xr.DataArray, months: slice) -> np.ndarray:
    """Seasonal means: the time axis (last) becomes years."""
    values = monthly.transpose(..., "time").values
    return values.reshape(*values.shape[:-1], -1, 12)[..., months].mean(-1)


def mean_interval(samples: np.ndarray, extra: float = 0.0) -> tuple[np.ndarray, ...]:
    """Mean over independent runs (axis 0), 95% interval and two-sided p-value.

    `extra` adds variance shared by all runs, as a fraction of the variance of one run.
    """
    n = len(samples)
    mean = samples.mean(0)
    error = samples.std(0, ddof=1) * np.sqrt(1 / n + extra)
    half = stats.t.ppf(0.975, n - 1) * error
    return mean, mean - half, mean + half, 2 * stats.t.sf(np.abs(mean / error), n - 1)


def pacemaker_slopes(target: np.ndarray, forced: np.ndarray, driver: np.ndarray) -> np.ndarray:
    """Slope on the driver (year) for each run, after removing the warming signal.

    target: (run, variable, year); forced: (variable, year).
    """
    x = driver - driver.mean()
    return (target - forced) @ x / (x @ x)


def label(low: np.ndarray, high: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Classify the effects of one family (last axis): present, negligible or undetermined."""
    present = stats.false_discovery_control(p, axis=-1) < 0.05
    small = (low > -NEGLIGIBLE) & (high < NEGLIGIBLE)
    return np.select([present, small], ["present", "negligible"], "undetermined")


def internal_sd(free: np.ndarray) -> np.ndarray:
    """Year-to-year standard deviation around the ensemble mean: (run, ..., year)."""
    members = len(free)
    return np.sqrt(((free - free.mean(0)) ** 2).mean((0, -1)) * members / (members - 1))


def table(names, interval, scale, per_unit, **keys) -> pd.DataFrame:
    """One row per variable. Effects are divided by `scale` to make them comparable."""
    mean, low, high, p = interval
    rows = pd.DataFrame({"target": names, "effect": mean / scale, "p": p})
    rows["low"], rows["high"] = low / scale, high / scale
    rows["label"] = label(rows.low.values, rows.high.values, p)
    rows["physical"] = mean * per_unit
    return rows.assign(**keys)


def eligible(series: xr.Dataset, sd: np.ndarray) -> np.ndarray:
    """Regions whose ice varies enough in this season to be tested, plus the whole Arctic."""
    varies = sd >= MINIMUM_VARIABILITY * series.ocean_area.values
    return varies | (series.region.values == WHOLE_ARCTIC)


def enso_effects(data: Path, model: str) -> pd.DataFrame:
    """Effect of October-December Nino3.4 on later ice and on North Pacific pressure."""
    nudged = xr.load_dataset(data / "series" / f"{model}_pacemaker.nc")
    free = xr.load_dataset(data / "series" / f"{model}_free.nc").sel(time=nudged.time)
    driver = (by_year(nudged.nino34, OND).mean(0) - by_year(free.nino34, OND).mean(0))[:-1]
    sd_driver, extra = driver.std(ddof=1), 1 / free.sizes["run"]
    out = []
    for season, months in SEASONS.items():
        target, control = (by_year(s.ice_area, months)[..., 1:] for s in (nudged, free))
        sd = internal_sd(control)
        keep = eligible(free, sd)
        slopes = pacemaker_slopes(target, control.mean(0), driver)[:, keep]
        interval = mean_interval(slopes * sd_driver, extra)
        names, unit = free.region.values[keep], 1000 / sd_driver  # thousand km2 per degree
        out.append(table(names, interval, sd[keep], unit, link="ENSO", season=season))
    pressure, control = (by_year(s.npi, JFM)[:, None, 1:] for s in (nudged, free))
    slopes = pacemaker_slopes(pressure, control.mean(0), driver) * sd_driver
    interval, sd = mean_interval(slopes, extra), internal_sd(control)
    names = ["North Pacific pressure"]  # hPa per degree
    out.append(table(names, interval, sd, 1 / sd_driver, link="ENSO", season="winter"))
    return pd.concat(out).assign(model=model)


def atlantic_effects(data: Path, model: str) -> pd.DataFrame:
    """Half the warm-minus-cold difference: the effect of one standard deviation."""
    warm, cold = (
        xr.load_dataset(data / "series" / f"{model}_{state}.nc") for state in ("warm", "cold")
    )
    if list(warm.run.values) != list(cold.run.values):
        raise ValueError(f"{model}: warm and cold runs do not match")
    out = []
    for season, months in SEASONS.items():
        up, down = (by_year(s.ice_area, months)[..., 1:] for s in (warm, cold))
        sd = np.sqrt((up.var(-1, ddof=1).mean(0) + down.var(-1, ddof=1).mean(0)) / 2)
        keep = eligible(warm, sd)
        half = (up - down).mean(-1)[:, keep] / 2
        names = warm.region.values[keep]
        out.append(
            table(names, mean_interval(half), sd[keep], 1000, link="Atlantic", season=season)
        )
    return pd.concat(out).assign(model=model)


def enso_placebo(data: Path, model: str, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Labels (draw, region) when free-running simulations pose as pacemaker runs."""
    nudged = xr.load_dataset(data / "series" / f"{model}_pacemaker.nc")
    free = xr.load_dataset(data / "series" / f"{model}_free.nc").sel(time=nudged.time)
    driver = (by_year(nudged.nino34, OND).mean(0) - by_year(free.nino34, OND).mean(0))[:-1]
    ice = by_year(free.ice_area, JFM)[..., 1:]
    sd = internal_sd(ice)
    ice, sd = ice[:, eligible(free, sd)], sd[eligible(free, sd)]
    runs, labels = nudged.sizes["run"], []
    for _ in range(draws):
        order = rng.permutation(len(ice))
        posing, rest = ice[order[:runs]], ice[order[runs:]]
        slopes = pacemaker_slopes(posing, rest.mean(0), driver) * driver.std(ddof=1)
        _, low, high, p = mean_interval(slopes, 1 / len(rest))
        labels.append(label(low / sd, high / sd, p))
    return np.array(labels)


def atlantic_placebo(data: Path, model: str, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Labels (draw, region) when cold runs are paired with each other."""
    cold = xr.load_dataset(data / "series" / f"{model}_cold.nc")
    ice = by_year(cold.ice_area, JFM)[..., 1:]
    sd = np.sqrt(ice.var(-1, ddof=1).mean(0))
    keep, labels = eligible(cold, sd), []
    means, sd = ice.mean(-1)[:, keep], sd[keep]
    for _ in range(draws):
        first, second = np.array_split(rng.permutation(len(means) // 2 * 2), 2)
        _, low, high, p = mean_interval((means[first] - means[second]) / 2)
        labels.append(label(low / sd, high / sd, p))
    return np.array(labels)


def decide(effects: pd.DataFrame) -> dict[str, bool]:
    """Apply the go/no-go rule to the winter results."""
    found = effects[(effects.season == "winter") & (effects.label == "present")]
    control = found.target == "North Pacific pressure"
    models = {
        "control": set(found[control].model),
        "ENSO": set(found[~control & (found.link == "ENSO")].model),
        "Atlantic": set(found[found.link == "Atlantic"].model),
    }
    return {
        "positive control present in both models": len(models["control"]) == 2,
        "ENSO affects ice in both models": len(models["ENSO"]) == 2,
        "Atlantic affects ice in two models": len(models["Atlantic"]) >= 2,
    }
