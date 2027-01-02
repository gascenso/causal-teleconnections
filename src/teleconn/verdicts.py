"""Experiment 5: published claims about the real Arctic, judged by calibrated methods.

The same methods run on the observations and on simulated records of the same winters. The
choices made here are fixed in docs/research_plan.md, section 3.12.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import permutations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from teleconn import methods
from teleconn.failures import ALL_MODELS, control_for, hit_shares, true_signs
from teleconn.observations import load_observations
from teleconn.records import RECORDS, Simulations, cut, seasonal
from teleconn.scores import THRESHOLD
from teleconn.trials import AUTUMN, DRIVERS, METHODS, PRESSURE, WINTER, apply_methods, links
from teleconn.truth import JFM, by_year, eligible, internal_sd

LAST = 2026
LENGTHS = {"45": "satellite", "75": "hadisst"}  # Ice data used for the observations.
REMOVED = ("warming curve", "linear trend", "global temperature")
WINTERS = 75
PAIRS = 500
NEXT_YEAR = ("Baffin-Labrador", "Barents-Kara", "Okhotsk")
NEXT_YEAR_METHODS = ("lagged regression", "Granger")
TIMED = [name for name in METHODS if name not in (METHODS[0], METHODS[-1])]  # Give a direction.
CLAIMS = {
    "control": ("El Nino -> pressure", ("lagged regression", "Granger")),
    "A": ("Barents-Kara -> NAO", ("PCMCI+",)),
    "B": ("El Nino -> ice", ("cross mapping", "information flow")),
    "C": ("Atlantic -> ice", ("cross mapping", "information flow")),
}


class World(NamedTuple):
    """Records of one model, or of the observations. Their last winters are aligned."""

    recent: Simulations  # Winters up to 2026.
    older: Simulations | None  # Up to 2014, for simulations without a scenario run.
    curves: tuple[np.ndarray, np.ndarray]  # Warming (winter, season) of the other models.
    targets: list[str]


@cache
def warming(data: Path, model: str) -> xr.DataArray:
    """Global temperature (time) averaged over the simulations of a model, 1920-2026."""
    free, recent = (
        xr.load_dataset(data / "series" / f"{model}_{part}.nc").gmst for part in ("free", "recent")
    )
    # Fewer simulations have a scenario run. Correct for their mean difference from the others.
    month = free.time.dt.month
    reference = free.time.dt.year > 1994
    same, every = (
        g.mean("run").where(reference).groupby(month).mean()
        for g in (free.sel(run=recent.run), free)
    )
    later = recent.mean("run").groupby("time.month") - same + 0
    later = later.groupby("time.month") + every
    return xr.concat([free.mean("run"), later.drop_vars("month", errors="ignore")], "time")


def season_means(monthly: np.ndarray) -> np.ndarray:
    """Seasonal means (winter, season) of one monthly series of whole years."""
    names = ["nino34", "amv", "nao", "gmst", "npi"]
    time = pd.date_range(f"{LAST - len(monthly) // 12 + 1}-01", periods=len(monthly), freq="MS")
    series = xr.Dataset(
        {name: (("run", "time"), monthly[None]) for name in names}
        | {"ice_area": (("run", "time", "region"), monthly[None, :, None])},
        {"time": time, "region": ["any"]},
    )
    return seasonal(series, LAST)[0][0, 0]


def curve(data: Path, without: str | None, last: int) -> np.ndarray:
    """Warming (winter, season) averaged over the models, ending in the winter `last`."""
    used = [warming(data, model) for model in ALL_MODELS if model != without]
    joined = sum((w - w.mean()).sel(time=slice(None, str(last))).values for w in used) / len(used)
    return season_means(joined)[-WINTERS:]


@cache
def world(data: Path, name: str, ice: str) -> World:
    if name == "observed":
        series = load_observations(data, ice)
        values, names = seasonal(series, LAST)
        winter = by_year(series.ice_area, JFM)[..., 1:]
        ocean = xr.load_dataset(data / "series" / "CESM2_free.nc").ocean_area
        keep = eligible(series.assign(ocean_area=ocean), (winter - trend_line(winter)).std(-1)[0])
        targets = [PRESSURE, *series.region.values[keep].tolist()]
        recent = Simulations(values, values[0], names)
        return World(recent, None, (curve(data, None, LAST), None), targets)
    free, later = (
        xr.load_dataset(data / "series" / f"{name}_{part}.nc") for part in ("free", "recent")
    )
    keep = eligible(free, internal_sd(by_year(free.ice_area, JFM)[..., -WINTERS:]))
    joined = xr.concat([free.sel(run=later.run), later], "time", data_vars="minimal")
    values, names = seasonal(joined, LAST)
    rest = free.sel(run=~free.run.isin(later.run))
    older = Simulations(seasonal(rest)[0], values[0], names) if rest.sizes["run"] else None
    curves = curve(data, name, LAST), curve(data, name, 2014)
    targets = [PRESSURE, *free.region.values[keep].tolist()]
    return World(Simulations(values, values[0], names), older, curves, targets)


def trend_line(values: np.ndarray) -> np.ndarray:
    """Linear fit along the last axis."""
    time = np.arange(values.shape[-1]) - (values.shape[-1] - 1) / 2
    slope = (values @ time) / (time @ time)
    return values.mean(-1, keepdims=True) + slope[..., None] * time


def treated(simulations, warming_curve, record: str, index_run: int, other_run: int):
    """The record with warming removed in each way: (name for the methods, rows, raw rows)."""
    shape, pair = RECORDS[record], (np.array([index_run]), np.array([other_run]))
    raw = cut(simulations, shape, "none", *pair)
    at = simulations.variables.index("gmst")
    rows, changed = control_for(warming_curve[-shape.winters :], raw, at)
    yield "global temperature", rows, changed
    yield "trend", cut(simulations, shape, "trend", *pair), raw
    yield "global temperature", cut(simulations, shape, "global temperature", *pair), raw


def apply(data: Path, name: str, record: str, draws: list[tuple]) -> tuple[np.ndarray, ...]:
    """Strength and p (draw, treatment, 2, method, link), and the same for claim D."""
    place, usual, next_year = world(data, name, LENGTHS[record]), [], []
    for number, part, index_run, other_run in draws:
        simulations = place.recent if part == "recent" else place.older
        warming_curve = place.curves[part != "recent"]
        names, winters = simulations.variables, RECORDS[record].winters
        one, two = [], []
        for step, (treatment, rows, raw) in enumerate(
            treated(simulations, warming_curve, record, index_run, other_run)
        ):
            rng = np.random.default_rng([51, number, step])
            one.append(apply_methods(rows, raw, names, place.targets, winters, treatment, rng))
            nao, result = rows[names.index("nao"), :, WINTER], []
            for region in NEXT_YEAR:
                ice = rows[names.index(region), :, WINTER]
                past = nao[:-1, None]
                result.append(
                    [methods.granger(ice[:-1], nao[1:]), methods.granger(ice[:-1], nao[1:], past)]
                )
            two.append(np.transpose(result))  # (strength and p, method, region)
        usual.append(one)
        next_year.append(two)
    return np.array(usual), np.array(next_year)


def choose_pairs(runs: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Ordered pairs of different simulations: all of them, or PAIRS at random."""
    pairs = list(permutations(range(runs), 2))
    if len(pairs) <= PAIRS:
        return pairs
    return [pairs[i] for i in rng.choice(len(pairs), PAIRS, replace=False)]


def run_records(data: Path, outputs: Path, workers: int = 16) -> None:
    """Run every method on observed and simulated records; one file each in outputs/real/."""
    folder = outputs / "real"
    folder.mkdir(parents=True, exist_ok=True)
    for library in ("OMP", "OPENBLAS", "MKL"):  # The workers already fill the processor.
        os.environ[f"{library}_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(workers) as pool:
        for record, ice in LENGTHS.items():
            for name in ("observed", *ALL_MODELS):
                place, rng = world(data, name, ice), np.random.default_rng(52)
                runs = len(place.recent.values)
                kinds = {"same": [("recent", run, run) for run in range(runs)]}
                if place.older:
                    older = range(len(place.older.values))
                    kinds["same"] += [("older", run, run) for run in older]
                if name != "observed":
                    kinds["cross"] = [("recent", *pair) for pair in choose_pairs(runs, rng)]
                for kind, chosen in kinds.items():
                    draws = [(number, *draw) for number, draw in enumerate(chosen)]
                    jobs = [
                        pool.submit(apply, data, name, record, draws[k : k + 5])
                        for k in range(0, len(draws), 5)
                    ]
                    parts = zip(*(job.result() for job in jobs), strict=True)
                    save(folder / f"{name}_{kind}_{record}.nc", place.targets, *parts)
                    print(f"{name} {kind} {record}: {len(draws)} records", flush=True)


def save(path: Path, targets: list[str], usual: tuple, next_year: tuple) -> None:
    usual, next_year = np.concatenate(usual), np.concatenate(next_year)
    dims, pairs = ("draw", "removed", "part", "method", "link"), links(targets)
    xr.Dataset(
        {
            "result": (dims, usual.astype("float32")),
            "next_year": (
                ("draw", "removed", "part", "simple_method", "region"),
                next_year.astype("float32"),
            ),
        },
        {
            "removed": list(REMOVED),
            "part": ["strength", "p"],
            "method": METHODS,
            "driver": ("link", [a for a, _ in pairs]),
            "target": ("link", [b for _, b in pairs]),
            "simple_method": list(NEXT_YEAR_METHODS),
            "region": list(NEXT_YEAR),
        },
    ).to_netcdf(path)


def opened(outputs: Path, name: str, kind: str, record: str) -> tuple[np.ndarray, list, list]:
    """Results (draw, treatment, part, method, link) with claim D added as further links."""
    with xr.open_dataset(outputs / "real" / f"{name}_{kind}_{record}.nc") as file:
        usual, later = file.result.values, file.next_year.values
        pairs = list(zip(file.driver.values, file.target.values, strict=True))
    extra = np.full((*usual.shape[:-1], len(NEXT_YEAR)), np.nan, "float32")
    places = [METHODS.index(method) for method in NEXT_YEAR_METHODS]
    extra[:, :, :, places] = later
    pairs += [(region, "NAO next year") for region in NEXT_YEAR]
    return np.concatenate([usual, extra], axis=-1), pairs


def claim_of(driver: str, target: str) -> str:
    if (driver, target) == ("nino34", PRESSURE):
        return "control"
    if target == "NAO next year":
        return "D"
    if (driver, target) == ("Barents-Kara", "nao"):
        return "A"
    return {"nino34": "B", "amv": "C"}.get(driver, "") if target not in DRIVERS else ""


def calibrate(outputs: Path, record: str) -> pd.DataFrame:
    """Every observed link with its usual and calibrated p-value."""
    observed, pairs = opened(outputs, "observed", "same", record)
    nulls = {model: opened(outputs, model, "cross", record) for model in ALL_MODELS}
    sames = {model: opened(outputs, model, "same", record) for model in ALL_MODELS}
    rows = []
    for (i, removed), (j, method), (k, pair) in (
        (a, b, c) for a in enumerate(REMOVED) for b in enumerate(METHODS) for c in enumerate(pairs)
    ):
        strength, p = observed[0, i, :, j, k]
        if np.isnan(p):
            continue
        null = {m: v[:, i, 1, j, q.index(pair)] for m, (v, q) in nulls.items() if pair in q}
        by_model = np.array([(v <= p).mean() for v in null.values()])
        size = sum(len(v) for v in null.values())
        limit = calibrated_threshold(list(null.values()))
        same = [v[:, i, :, j, q.index(pair)] for v, q in sames.values() if pair in q]
        rows.append({
            "record": record, "removed": removed, "method": method, "driver": pair[0],
            "target": pair[1], "claim": claim_of(*pair), "strength": strength, "p": p,
            "calibrated": 1.0 if p >= 1 else max(by_model.mean(), 1 / (size + 1)),
            "calibrated_low": by_model.min(), "calibrated_high": by_model.max(),
            "threshold": limit, "usual_false_alarms": np.mean(
                [(v < THRESHOLD).mean() for v in null.values()]),
            "same_simulation": np.mean([(v[:, 1] <= limit).mean() for v in same]),
            "rank_in_simulations": np.mean([(v[:, 0] < strength).mean() for v in same]),
        })  # fmt: skip
    table = pd.DataFrame(rows)
    table["corrected"] = np.nan
    chosen = table.claim != ""
    for _, family in table[chosen].groupby(["removed", "method", "claim"]):
        table.loc[family.index, "corrected"] = stats.false_discovery_control(family.calibrated)
    table["found"] = table.corrected < THRESHOLD
    return table


def calibrated_threshold(nulls: list[np.ndarray]) -> float:
    """Largest p-value that keeps false alarms at 5% on average over the models."""
    candidates = np.unique(np.concatenate([v[v < 1] for v in nulls]))
    share = np.mean([(v[:, None] <= candidates).mean(0) for v in nulls], axis=0)
    allowed = candidates[share <= THRESHOLD]
    return float(allowed.max()) if len(allowed) else 0.0


def beliefs(data: Path, outputs: Path, record: str, table: pd.DataFrame) -> pd.DataFrame:
    """Hit rates of real links at the calibrated threshold, and what a result then means."""
    rows = []
    limits = table.set_index(["removed", "method", "driver", "target"]).threshold
    for model in ALL_MODELS:
        same, pairs = opened(outputs, model, "same", record)
        cross, _ = opened(outputs, model, "cross", record)
        sign = true_signs(data, model, pairs)
        for i, removed in enumerate(REMOVED):
            for k in np.flatnonzero(sign):
                limit = np.array([limits.get((removed, m, *pairs[k]), np.nan) for m in METHODS])
                if np.isnan(limit).all():  # This region was not tested in the observations.
                    continue
                for values, column in ((same, "hit"), (cross, "false_alarm")):
                    one = values[:, i][..., [k]].copy()
                    # Express p relative to the calibrated limit, so the usual scoring applies.
                    one[:, 1] = np.where(one[:, 1] <= limit[:, None], 0.0, 1.0)
                    share = hit_shares(one, sign[[k]], METHODS, [pairs[k]])
                    share = share.right_sign if column == "hit" else share.share
                    for method, value in zip(METHODS, share, strict=True):
                        rows.append({"record": record, "removed": removed, "model": model,
                                     "claim": claim_of(*pairs[k]), "driver": pairs[k][0],
                                     "target": pairs[k][1], "method": method,
                                     "measure": column, "value": value})  # fmt: skip
    keys = ["record", "removed", "claim", "method"]
    found = pd.DataFrame(rows).pivot_table(index=keys, columns="measure", values="value")
    found["belief_if_found"] = found.hit / (found.hit + THRESHOLD)
    found["belief_if_missed"] = (1 - found.hit) / (1 - found.hit + 1 - THRESHOLD)
    return found.reset_index()


def ice_leads(outputs: Path, record: str) -> pd.DataFrame:
    """Claim E: transfer entropy from ice to index minus the reverse, averaged over links."""
    wanted = [METHODS.index(f"transfer entropy, {kind}") for kind in ("compact", "manuscript")]

    def lead(name, kind):
        values, pairs = opened(outputs, name, kind, record)
        out = [k for k, (a, b) in enumerate(pairs) if b in DRIVERS and a != PRESSURE]
        back = [pairs.index(pairs[k][::-1]) for k in out]
        strength = values[:, :, 0][:, :, wanted]
        return (strength[..., out] - strength[..., back]).mean(-1)  # (draw, removed, method)

    observed, rows = lead("observed", "same")[0], []
    for kind in ("cross", "same"):
        simulated = {model: lead(model, kind) for model in ALL_MODELS}
        for i, removed in enumerate(REMOVED):
            for j, method in enumerate(wanted):
                values = [v[:, i, j] for v in simulated.values()]
                rows.append({
                    "record": record, "removed": removed, "method": METHODS[method],
                    "compared_with": "unrelated pairs" if kind == "cross" else "same simulation",
                    "observed": observed[i, j], "simulated": np.mean([v.mean() for v in values]),
                    "ice_leads": np.mean([(v > 0).mean() for v in values]),
                    "at_least_observed": np.mean([(v >= observed[i, j]).mean() for v in values]),
                })  # fmt: skip
    return pd.DataFrame(rows)


def verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """For each link of a claim: which methods find it, before and after calibration."""
    rows = []
    own = {claim: names for claim, (_, names) in CLAIMS.items()} | {"D": NEXT_YEAR_METHODS}
    chosen = table[table.claim != ""]
    for (record, claim, driver, target), link in chosen.groupby(
        ["record", "claim", "driver", "target"], sort=False
    ):
        curve_only = link[link.removed == "warming curve"]
        common = link[link.removed == "global temperature"]
        timed = curve_only[curve_only.method.isin(TIMED)]
        found = timed[timed.found].method.tolist()
        mine = [name for name in found if name in own[claim]]
        rows.append({
            "record": record, "claim": claim, "driver": driver, "target": target,
            "usual_practice": (common[common.method.isin(TIMED)].p < THRESHOLD).sum(),
            "usual_with_curve": (timed.p < THRESHOLD).sum(),
            "calibrated": (timed.calibrated < THRESHOLD).sum(), "found": len(found),
            "methods": len(timed), "found_by": "; ".join(found),
            "verdict": "holds" if mine else "found otherwise" if found else "not found",
        })  # fmt: skip
    return pd.DataFrame(rows)


def memory(data: Path, record: str) -> pd.DataFrame:
    """Correlation with the year before, after removing the warming curve: how slow is it?"""
    rows = []
    for name in ("observed", *ALL_MODELS):
        place = world(data, name, LENGTHS[record])
        names = place.recent.variables
        for run in range(len(place.recent.values)):
            _, rows_, _ = next(treated(place.recent, place.curves[0], record, run, run))
            for series in (*DRIVERS, *place.targets):
                x = rows_[names.index(series), :, AUTUMN if series in DRIVERS else WINTER]
                r = (x[1:] * x[:-1]).sum() / (x**2).sum()
                rows.append({"record": record, "source": name, "series": series, "memory": r})
    return pd.DataFrame(rows).groupby(["record", "series", "source"]).memory.mean().reset_index()


def verdicts_report(data: Path, outputs: Path) -> None:
    """Run what is missing and write outputs/real_*.csv."""
    if not (outputs / "real" / f"{ALL_MODELS[-1]}_cross_75.nc").exists():
        run_records(data, outputs)
    tables = {"links": [], "beliefs": [], "ice_leads": [], "memory": []}
    for record in LENGTHS:
        links_table = calibrate(outputs, record)
        tables["links"].append(links_table)
        tables["beliefs"].append(beliefs(data, outputs, record, links_table))
        tables["ice_leads"].append(ice_leads(outputs, record))
        tables["memory"].append(memory(data, record))
    tables = {name: pd.concat(parts) for name, parts in tables.items()}
    tables["verdicts"] = verdicts(tables["links"])
    for name, table in tables.items():
        table.to_csv(outputs / f"real_{name}.csv", index=False, float_format="%.4g")
    print(tables["verdicts"].to_string(index=False))
