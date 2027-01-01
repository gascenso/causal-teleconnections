"""Experiments 1 and 3: turn reported links into error rates.

The scoring rules are fixed in docs/research_plan.md, section 3.9.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from teleconn.records import RECORDS
from teleconn.trials import PRESSURE
from teleconn.truth import atlantic_effects, enso_effects

THRESHOLD = 0.05
SIGNED = ("same-season correlation", "lagged regression", "Granger", "PCMCI+")
RESAMPLES = 1000
NAMES = {"nino34": "El Nino", "amv": "Atlantic", "nao": "NAO", "npi": "pressure"}
AXES, ENDS = ("treatment", "method"), ("driver", "target")


def open_trials(outputs: Path, model: str, kind: str, record: str) -> xr.Dataset | None:
    path = outputs / "trials" / f"{model}_{kind}_{record}.nc"
    return xr.load_dataset(path) if path.exists() else None


def known_truth(data: Path, model: str) -> pd.DataFrame:
    """Winter effects from the intervention experiments, if this model has any."""
    tables = []
    for driver, experiment, effects in (
        ("nino34", "pacemaker", enso_effects),
        ("amv", "warm", atlantic_effects),
    ):
        if (data / "series" / f"{model}_{experiment}.nc").exists():
            tables.append(effects(data, model).assign(driver=driver))
    if not tables:
        return pd.DataFrame()
    table = pd.concat(tables).replace({"target": {"North Pacific pressure": PRESSURE}})
    return table[table.season == "winter"][[*ENDS, "effect", "label"]]


def rates(hits: np.ndarray, trials: xr.Dataset, kind: str, runs: int) -> tuple[np.ndarray, ...]:
    """Mean of hits (draw, ...) with a 95% interval that allows for shared simulations."""
    mean, size = hits.mean(0), trials.sizes["position"]
    if kind == "cross" and size == 1:
        # Resample simulations. A pair counts as often as both its members were drawn.
        rng = np.random.default_rng(0)
        drawn = rng.multinomial(runs, np.full(runs, 1 / runs), RESAMPLES)
        weight = drawn[:, trials.index_run[:, 0]] * drawn[:, trials.other_run[:, 0]]
        weight = weight / weight.sum(1, keepdims=True)
        samples = np.tensordot(weight, hits.astype(float), axes=1)
        return mean, *np.quantile(samples, [0.025, 0.975], axis=0)
    return mean, *wilson(mean, runs / size)


def wilson(share: np.ndarray, n: float) -> tuple[np.ndarray, np.ndarray]:
    """95% interval of a proportion observed in n independent cases."""
    z = stats.norm.ppf(0.975)
    middle = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
    return middle - half, middle + half


def groups(trials: xr.Dataset) -> np.ndarray:
    """Name each link by its kind, such as "El Nino -> ice"."""
    drivers, targets = ([NAMES.get(e, "ice") for e in trials[k].values] for k in ENDS)
    return np.array([f"{a} -> {b}" for a, b in zip(drivers, targets, strict=True)])


def frame(values: dict[str, np.ndarray], trials: xr.Dataset, last: pd.Index) -> pd.DataFrame:
    """Long table from arrays (treatment, method, last)."""
    axes = [trials[a].values for a in AXES] + [last]
    index = pd.MultiIndex.from_product(axes, names=[*AXES, last.name])
    return pd.DataFrame({k: np.ravel(v) for k, v in values.items()}, index).reset_index()


def group_rates(outputs: Path, model: str, kind: str, record: str, runs: int) -> pd.DataFrame:
    """Share of records with a reported link, averaged over the links of each group."""
    trials = open_trials(outputs, model, kind, record)
    if trials is None:
        return pd.DataFrame()
    found, group = trials.p.values < THRESHOLD, groups(trials)
    names = pd.Index(np.unique(group), name="group")
    hits = np.stack([found[..., group == name].mean(-1) for name in names], axis=-1)
    share, low, high = rates(hits, trials, kind, runs)
    table = frame({"rate": share, "low": low, "high": high}, trials, names)
    return table.assign(model=model, kind=kind, record=record)


def recovery(outputs: Path, model: str, record: str, runs: int, truth) -> pd.DataFrame:
    """Hit, wrong-sign and false-alarm rates of each link whose true effect is known.

    truth: table with driver, target, effect and label.
    """
    same, cross = (open_trials(outputs, model, kind, record) for kind in ("same", "cross"))
    if same is None or cross is None or truth.empty:
        return pd.DataFrame()
    link = pd.Index(range(same.sizes["link"]), name="link")
    place = pd.DataFrame({"driver": same.driver, "target": same.target, "link": link})
    effect = place.merge(truth, how="left").effect.values
    found = same.p.values < THRESHOLD
    signed = np.isin(same.method.values, SIGNED)[:, None]
    agrees = np.sign(same.strength.values) == np.sign(effect)
    hit, low, high = rates(found & (agrees | ~signed), same, "same", runs)
    wrong = np.where(signed, (found & ~agrees).mean(0), np.nan)
    false = (cross.p.values < THRESHOLD).mean(0)
    values = {"hit": hit, "low": low, "high": high, "wrong_sign": wrong, "false_alarm": false}
    table = frame(values, same, link).merge(place).drop(columns="link").merge(truth)
    table["informativeness"] = table.hit / table.false_alarm.replace(0, np.nan)
    return table.assign(model=model, record=record)


def years_needed(table: pd.DataFrame, goal: float = 0.8) -> float:
    """Record length at which the hit rate first reaches `goal`. Infinite if it never does."""
    table = table[table.record != "45 early"]
    years = np.array([RECORDS[r].winters * RECORDS[r].simulations for r in table.record])
    order = np.argsort(years)
    years, hit = np.log(years[order]), table.hit.values[order]
    above = np.flatnonzero(hit >= goal)
    if len(above) == 0:
        return np.inf
    i = above[0]
    if i == 0:
        return float(np.exp(years[0]))
    share = (goal - hit[i - 1]) / (hit[i] - hit[i - 1])
    return float(np.exp(years[i - 1] + share * (years[i] - years[i - 1])))
