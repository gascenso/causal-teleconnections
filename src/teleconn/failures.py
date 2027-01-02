"""Experiment 4: why do the methods fail?

Each test repeats earlier records with one thing changed. The choices made here are fixed in
docs/research_plan.md, section 3.11.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from teleconn import methods
from teleconn.ensembles import MODELS, urals_pressure
from teleconn.ice_removal import GROUPS, ice_effects, imposed_ice, interval, weighted
from teleconn.records import INDICES, MONTHS, RECORDS, cut
from teleconn.report import right_figure, why_figure
from teleconn.scores import NAMES, SIGNED, THRESHOLD, known_truth, open_trials
from teleconn.trials import (
    AUTUMN,
    DRIVERS,
    METHODS,
    PRESSURE,
    SURROGATES,
    SURROGATES_LONG,
    WINTER,
    apply_methods,
    links,
    load,
)
from teleconn.truth import JFM, OND, atlantic_effects, by_year, enso_effects, internal_sd

ALL_MODELS = ("CESM2", *MODELS)
PACIFIC_MODELS = ("CESM2", "IPSL-CM6A-LR")
ATLANTIC_MODELS = ("IPSL-CM6A-LR", "EC-Earth3")
NOISE_COLUMNS, NOISE_REPEATS = (0, 1, 2, 5, 10), 5
SCRAMBLED = [f"scrambled_{number}" for number in range(1, NOISE_REPEATS + 1)]
CONTROLS = ("third simulation", "own average", "other models")
MONTHLY = {"winter months": range(1, 4), "all months": range(1, 13)}  # 1 is January.
MONTHLY_METHODS = ("lagged regression", "Granger", "transfer entropy, compact")
STUDY_WINTERS = 75  # 1940-2014.


simulations = cache(load)  # Each process reads a model once.


def spread(pool, work, cases: list[tuple], step: int = 10) -> list[np.ndarray]:
    """Run work(*case, draws) in parallel. Each case is (arguments, draws)."""
    jobs = [
        [pool.submit(work, *case, draws[k : k + step]) for k in range(0, len(draws), step)]
        for case, draws in cases
    ]
    return [np.concatenate([job.result() for job in blocks]) for blocks in jobs]


def draws_of(outputs: Path, model: str, kind: str, record: str) -> list[tuple]:
    """The simulations used for each record in Experiments 1 and 3."""
    trials = open_trials(outputs, model, kind, record)
    runs = zip(trials.index_run.values, trials.other_run.values, strict=True)
    return [(number, *pair) for number, pair in enumerate(runs)]


def group(driver: str, target: str) -> str:
    return f"{NAMES.get(driver, 'ice')} -> {NAMES.get(target, 'ice')}"


def shares(found: np.ndarray, names, pairs, **keys) -> pd.DataFrame:
    """Share of records (axis 0) with a link, for each method (axis 1) and link (axis 2)."""
    table = pd.DataFrame(found.mean(0), index=pd.Index(names, name="method"))
    table = table.rename_axis(columns="link").stack().rename("share").reset_index()
    place = pd.DataFrame(pairs, columns=["driver", "target"]).rename_axis("link").reset_index()
    place["group"] = [group(*pair) for pair in pairs]
    return table.merge(place).drop(columns="link").assign(**keys)


def usual(outputs: Path, model: str, kind: str, record: str, treatment: str) -> np.ndarray:
    """Strengths and p-values (draw, 2, method, link) found in Experiments 1 and 3."""
    trials = open_trials(outputs, model, kind, record).sel(treatment=treatment)
    return np.stack([trials.strength.values, trials.p.values], axis=1)


# Test 1. Slow variability.


def scrambled(data, model, record, treatment, draws) -> np.ndarray:
    """All methods, with the winters of the indices in random order."""
    free, _, targets = simulations(data, model)
    shape, out = RECORDS[record], []
    indices = np.isin(free.variables, INDICES)
    for number, index_runs, other_runs in draws:
        rows, raw = (cut(free, shape, t, index_runs, other_runs) for t in (treatment, "none"))
        rng = np.random.default_rng([41, number])
        order = rng.permutation(shape.winters)
        for table in (rows, raw):
            table[indices] = table[indices][:, order]
        names = free.variables
        out.append(apply_methods(rows, raw, names, targets, shape.winters, treatment, rng))
    return np.array(out)


def yearly_memory(data: Path, model: str) -> dict[str, float]:
    """Correlation of each series with the next year: autumn indices, winter ice."""
    free, _, targets = simulations(data, model)
    values = (free.values - free.forced)[:, :, -STUDY_WINTERS:]
    memory = {}
    for name in (*DRIVERS, *targets):
        x = values[:, free.variables.index(name), :, AUTUMN if name in DRIVERS else WINTER]
        x = x - x.mean(1, keepdims=True)
        r = ((x[:, 1:] * x[:, :-1]).sum(1) / (x**2).sum(1)).mean()
        memory[name] = (r + 1 / STUDY_WINTERS) / (1 - 3 / STUDY_WINTERS)  # Short-record bias.
    return memory


def expected_false_alarms(a: float, b: float, winters: int) -> float:
    """False alarms of a correlation test when both series remember the year before."""
    limit = stats.t.ppf(1 - THRESHOLD / 2, winters - 2)
    limit = limit / np.sqrt(winters - 2 + limit**2)
    return 2 * stats.norm.sf(limit / np.sqrt((1 + a * b) / (1 - a * b) / winters))


def slow_test(pool, data: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    cases = [(m, r, t) for m in ALL_MODELS for r in ("45", "75") for t in ("trend", "ideal")]
    jobs = [((data, m, r, t), draws_of(outputs, m, "cross", r)) for m, r, t in cases]
    tables = []
    for (model, record, treatment), new in zip(cases, spread(pool, scrambled, jobs), strict=True):
        pairs = links(simulations(data, model)[2])
        keys = {"model": model, "record": record, "treatment": treatment}
        for order, result in (
            ("real", usual(outputs, model, "cross", record, treatment)),
            ("scrambled", new),
        ):
            found = result[:, 1] < THRESHOLD
            tables.append(shares(found, METHODS, pairs, years_in=order, **keys))
    table = pd.concat(tables)
    place = (table.method == "lagged regression") & (table.treatment == "ideal")
    theory = table[place & (table.years_in == "real") & table.driver.isin(DRIVERS)].copy()
    memory = {model: yearly_memory(data, model) for model in ALL_MODELS}
    theory["driver_memory"] = [memory[r.model][r.driver] for r in theory.itertuples()]
    theory["target_memory"] = [memory[r.model][r.target] for r in theory.itertuples()]
    theory["expected"] = [
        expected_false_alarms(r.driver_memory, r.target_memory, int(r.record))
        for r in theory.itertuples()
    ]
    return {"slow": table, "slow_theory": theory}


# Test 2. Too many variables.


def manuscript_drop(data, model, draws) -> np.ndarray:
    """Transfer entropy (draw, control, link): none, global temperature, each scrambled copy."""
    free, _, targets = simulations(data, model)
    at, shape, out = free.variables.index, RECORDS["45"], []
    for number, index_runs, other_runs in draws:
        raw = cut(free, shape, "none", index_runs, other_runs)
        raw = raw / raw.std(1, keepdims=True).clip(1e-12)
        rng = np.random.default_rng([42, number])
        world = raw[at("gmst")][:, MONTHS]
        mixed = [world[rng.permutation(len(world))] for _ in range(NOISE_REPEATS)]
        result = []
        for driver, target in links(targets):
            x, y = raw[at(driver)][:, MONTHS], raw[at(target)]
            past = y[:, MONTHS[-1:]]
            controls = [past, *(np.column_stack([past, c]) for c in (world, *mixed))]
            later = y[:, [WINTER]]
            result.append([methods.transfer_entropy(x, later, c)[0] for c in controls])
        out.append(np.transpose(result))
    return np.array(out)


def noisy_controls(data, model, record, draws) -> np.ndarray:
    """p-values (draw, columns, repeat, method) of El Nino -> pressure with random controls."""
    free, _, _ = simulations(data, model)
    at, shape, out = free.variables.index, RECORDS[record], []
    shuffles = SURROGATES if shape.winters * shape.simulations < 300 else SURROGATES_LONG
    for number, index_runs, other_runs in draws:
        rows = cut(free, shape, "trend", index_runs, other_runs)
        rows = rows / rows.std(1, keepdims=True).clip(1e-12)
        x, y = rows[at("nino34")][:, AUTUMN], rows[at(PRESSURE)]
        rng = np.random.default_rng([43, number])
        result = np.zeros((len(NOISE_COLUMNS), NOISE_REPEATS, 2))
        for i, columns in enumerate(NOISE_COLUMNS):
            for repeat in range(NOISE_REPEATS):
                noise = rng.standard_normal((len(x), columns))
                control = np.column_stack([y[:, AUTUMN], noise])
                result[i, repeat, 0] = methods.granger(x, y[:, WINTER], control)[1]
                result[i, repeat, 1] = methods.transfer_entropy(
                    x[:, None], y[:, [WINTER]], control, shuffles, rng
                )[1]
        out.append(result)
    return np.array(out)


def drop_summary(drops: pd.DataFrame) -> pd.DataFrame:
    """How much of the drop caused by global temperature a scrambled copy of it reproduces.

    As in the earlier manuscript, negative values count as zero and links are summarised by their
    99th percentile. For El Nino -> pressure, one real link, the plain mean is used.
    """
    from_index = drops.driver.isin(DRIVERS) & (drops.target != PRESSURE)
    from_ice = drops.target.isin(DRIVERS) & (drops.driver != PRESSURE)
    pressure = (drops.driver == "nino34") & (drops.target == PRESSURE)
    rows = []
    for name, chosen in (("index -> ice", from_index), ("ice -> index", from_ice),
                         ("El Nino -> pressure", pressure)):  # fmt: skip
        values = drops.loc[chosen, ["none", "global_temperature", *SCRAMBLED]]
        one_link = name == "El Nino -> pressure"
        level = values.mean() if one_link else values.clip(lower=0).quantile(0.99)
        none, real, noise = level["none"], level["global_temperature"], level[SCRAMBLED].mean()
        rows.append({"links": name, "none": none, "global_temperature": real, "scrambled": noise,
                     "reproduced": (none - noise) / (none - real)})  # fmt: skip
    return pd.DataFrame(rows)


def many_test(pool, data: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    jobs = [((data, m), draws_of(outputs, m, "same", "45")) for m in ALL_MODELS]
    drops = []
    for model, result in zip(ALL_MODELS, spread(pool, manuscript_drop, jobs, 2), strict=True):
        pairs = links(simulations(data, model)[2])
        rows = np.moveaxis(result, 1, 2).reshape(-1, 2 + NOISE_REPEATS)
        table = pd.DataFrame(rows, columns=["none", "global_temperature", *SCRAMBLED])
        place = pd.DataFrame(pairs, columns=["driver", "target"])
        place["group"] = [group(*pair) for pair in pairs]
        place = pd.concat([place] * len(result), ignore_index=True)
        drops.append(pd.concat([place, table], axis=1).assign(model=model))
    cases = [(m, r) for m in PACIFIC_MODELS for r in ("45", "75", "150", "300")]
    jobs = [((data, m, r), draws_of(outputs, m, "same", r)) for m, r in cases]
    found = []
    for (model, record), p in zip(cases, spread(pool, noisy_controls, jobs, 2), strict=True):
        share = (p < THRESHOLD).mean((0, 2))
        for i, columns in enumerate(NOISE_COLUMNS):
            for method, value in zip(MONTHLY_METHODS[1:], share[i], strict=True):
                found.append({"model": model, "record": record, "noise_columns": columns,
                              "method": method, "share": value})  # fmt: skip
    drops = pd.concat(drops)
    return {
        "many_drop": drops,
        "many_summary": drop_summary(drops),
        "many_noise": pd.DataFrame(found),
    }


# Test 3. Global temperature.


def other_warming(data: Path, model: str) -> np.ndarray:
    """Global temperature (winter, season) averaged over the simulations of the other models."""
    others = [simulations(data, name)[0] for name in ALL_MODELS if name != model]
    return np.mean([o.forced[o.variables.index("gmst")] for o in others], axis=0)


def control_for(world: np.ndarray, raw: np.ndarray, at: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows with `world` (winter, season) regressed out, and untreated rows that contain it."""
    changed, world = raw.copy(), world - world.mean(0)
    changed[at] = world
    slope = np.einsum("vrc,rc->vc", changed, world) / (world**2).sum(0)
    return changed - slope[:, None] * world, changed


def warming_controls(data, model, record, draws) -> np.ndarray:
    """All methods (draw, control, 2, method, link) with other measures of the warming."""
    free, _, targets = simulations(data, model)
    shape, at, out = RECORDS[record], free.variables.index("gmst"), []
    winters = slice(-shape.winters, None)
    for number, index_runs, other_runs in draws:
        raw = cut(free, shape, "none", index_runs, other_runs)
        rng = np.random.default_rng([44, number])
        used = [index_runs[0], other_runs[0]]
        third = rng.choice(np.setdiff1d(np.arange(len(free.values)), used))
        result = []
        for world in (
            free.values[third, at, winters],
            free.forced[at, winters],
            other_warming(data, model)[winters],
        ):
            rows, changed = control_for(world, raw, at)
            names = free.variables
            result.append(
                apply_methods(
                    rows, changed, names, targets, shape.winters, "global temperature", rng
                )
            )
        out.append(result)
    return np.array(out)


def true_signs(data: Path, model: str, pairs: list[tuple]) -> np.ndarray:
    """Sign of the links labelled present (0 for the others)."""
    truth = known_truth(data, model)
    if truth.empty:
        return np.zeros(len(pairs))
    truth = truth[truth.label == "present"].set_index(["driver", "target"]).effect
    return np.array([np.sign(truth.get(pair, 0)) for pair in pairs])


def hit_shares(result: np.ndarray, sign: np.ndarray, names, pairs, **keys) -> pd.DataFrame:
    """Shares of links found, and found with the right sign where the method gives one.

    result: (draw, strength and p, method, link).
    """
    found = result[:, 1] < THRESHOLD
    signed = np.isin(names, SIGNED)[:, None]
    table = shares(found, names, pairs, **keys)
    table["right_sign"] = shares(
        found & ((np.sign(result[:, 0]) == sign) | ~signed), names, pairs
    ).share
    table["present"] = np.tile(sign != 0, len(names))
    return table


def warming_test(pool, data: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    cases = [(m, r, k) for m in ALL_MODELS for r in ("45", "75") for k in ("cross", "same")]
    jobs = [((data, m, r), draws_of(outputs, m, k, r)) for m, r, k in cases]
    tables = []
    for (model, record, kind), new in zip(
        cases, spread(pool, warming_controls, jobs, 5), strict=True
    ):
        pairs = links(simulations(data, model)[2])
        sign = true_signs(data, model, pairs)
        earlier = {
            "own global temperature": "global temperature",
            "linear trend": "trend",
            "ideal": "ideal",
        }
        results = {
            name: usual(outputs, model, kind, record, treatment)
            for name, treatment in earlier.items()
        } | {name: new[:, i] for i, name in enumerate(CONTROLS)}
        for name, result in results.items():
            keys = {"model": model, "record": record, "kind": kind, "control": name}
            tables.append(hit_shares(result, sign, METHODS, pairs, **keys))
    return {"warming": pd.concat(tables)}


# Test 4. Time averaging.


@cache
def monthly_values(data: Path, name: str) -> tuple[np.ndarray, list[str]]:
    """Monthly values (run, variable, winter, month), the last axis from December to December."""
    series = xr.load_dataset(data / "series" / f"{name}.nc")
    names = [*INDICES, PRESSURE]
    values = np.stack([series[n].transpose("run", "time").values for n in names], axis=1)
    ice = series.ice_area.transpose("run", "region", "time").values
    values = np.concatenate([values, ice], axis=1)
    january = np.arange(12, values.shape[-1], 12)
    return values[..., january[:, None] + np.arange(-1, 12)], [*names, *series.region.values]


def monthly_links(data, model, kind, treatment, draws) -> np.ndarray:
    """Strength and p (draw, 2, design, method, link) one month ahead in 45 winters."""
    _, _, targets = simulations(data, model)
    free, names = monthly_values(data, f"{model}_free")
    source = free if kind != "imposed" else monthly_values(data, f"{model}_pacemaker")[0]
    winters, pairs, out = RECORDS["45"].winters, links(targets), []
    years = np.arange(winters) - (winters - 1) / 2
    forced = free.mean(0)[:, -winters:]
    for number, index_runs, other_runs in draws:
        runs = np.where(np.isin(names, INDICES), index_runs[0], other_runs[0])
        rows = source[runs, np.arange(len(names)), -winters:]
        rows = rows - forced if treatment == "ideal" else rows
        rows = rows - rows.mean(1, keepdims=True)
        if treatment == "trend":
            slope = np.einsum("vwm,w->vm", rows, years) / (years @ years)
            rows = rows - slope[:, None] * years[:, None]
        rows = rows / rows.std(1, keepdims=True).clip(1e-12)
        rng = np.random.default_rng([45, number])
        result = np.full((2, len(MONTHLY), len(MONTHLY_METHODS), len(pairs)), np.nan)
        for i, (design, months) in enumerate(MONTHLY.items()):
            now, before = list(months), [m - 1 for m in months]
            for j, (driver, target) in enumerate(pairs):
                x = rows[names.index(driver)][:, before].ravel()
                y = rows[names.index(target)]
                later, past = y[:, now].ravel(), y[:, before].reshape(-1, 1)
                result[:, i, 0, j] = methods.granger(x, later)
                result[:, i, 1, j] = methods.granger(x, later, past)
                if design == "winter months":
                    result[:, i, 2, j] = methods.transfer_entropy(
                        x[:, None], later[:, None], past, SURROGATES, rng
                    )
        out.append(result)
    return np.array(out)


def monthly_test(pool, data: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    cases = [
        (m, k, t)
        for m in ALL_MODELS
        for k in ("cross", "same", "imposed")
        for t in ("trend", "ideal")
        if k != "imposed" or m in PACIFIC_MODELS
    ]
    jobs = [((data, m, k, t), draws_of(outputs, m, k, "45")) for m, k, t in cases]
    tables = []
    for (model, kind, treatment), new in zip(
        cases, spread(pool, monthly_links, jobs, 5), strict=True
    ):
        pairs = links(simulations(data, model)[2])
        sign = true_signs(data, model, pairs)
        places = [METHODS.index(name) for name in MONTHLY_METHODS]
        results = {"seasonal": usual(outputs, model, kind, "45", treatment)[:, :, places]}
        results |= {name: new[:, :, i] for i, name in enumerate(MONTHLY)}
        for name, result in results.items():
            keys = {"model": model, "kind": kind, "treatment": treatment, "data": name}
            table = hit_shares(result, sign, MONTHLY_METHODS, pairs, **keys)
            untested = (name == "all months") & (table.method == MONTHLY_METHODS[2])
            tables.append(table[~untested])
    return {"monthly": pd.concat(tables)}


# Test 5. Missing common causes.


def free_seasons(data: Path, model: str) -> tuple[dict, dict, dict]:
    """Seasonal means (run, winter) of free-running simulations, their average removed."""
    free = xr.load_dataset(data / "series" / f"{model}_free.nc")
    runs = free.run.values.tolist()
    monthly = {name: free[name].transpose("run", "time") for name in (*DRIVERS, PRESSURE)}
    monthly["urals"] = xr.DataArray(urals_pressure(data, model, runs), dims=("run", "time"))
    for region in free.region.values:
        monthly[region] = free.ice_area.sel(region=region).transpose("run", "time")
    monthly["rest of the Arctic"] = monthly["Whole Arctic"] - monthly["Barents-Kara"]

    def season(months, first, last):
        values = {name: by_year(v, months)[:, first:last] for name, v in monthly.items()}
        return {n: (v - v.mean(0))[:, -STUDY_WINTERS:] for n, v in values.items()}

    return season(slice(6, 9), 0, -1), season(OND, 0, -1), season(JFM, 1, None)


def member_slope(x: np.ndarray, y: np.ndarray, controls=()) -> tuple[float, float, int]:
    """Slope of y on x given the controls: mean over simulations, error, degrees of freedom."""
    slopes = []
    for run in range(len(y)):
        design = np.column_stack([x[run], np.ones_like(y[run]), *(c[run] for c in controls)])
        slopes.append(np.linalg.lstsq(design, y[run], rcond=None)[0][0])
    return np.mean(slopes), np.std(slopes, ddof=1) / np.sqrt(len(slopes)), len(slopes) - 1


def experiments(data: Path, model: str, ice: pd.DataFrame, autumn, winter) -> pd.DataFrame:
    """Every effect known from an experiment, in standard deviations of the free simulations."""
    rows = []

    def add(driver, target, slope, error, freedom):
        unit = internal_sd(autumn[driver]) / internal_sd(winter[target])
        rows.append({"model": model, "driver": driver, "target": target, "freedom": freedom}
                    | interval(slope * unit, error * unit, freedom))  # fmt: skip

    def add_table(table, driver, runs, per_unit):
        for row in table[table.season == "winter"].itertuples():
            target = PRESSURE if row.target == "North Pacific pressure" else row.target
            slope = row.physical * (1 if target == PRESSURE else 1e-3) / per_unit
            share = (row.high - row.low) / 2 / stats.t.ppf(0.975, runs - 1) / abs(row.effect)
            add(driver, target, slope, share * abs(slope), runs - 1)

    if model in PACIFIC_MODELS:
        add_table(enso_effects(data, model), "nino34", 10, 1)
    if model in ATLANTIC_MODELS:
        warm, cold = (
            xr.load_dataset(data / "series" / f"{model}_{s}.nc") for s in ("warm", "cold")
        )
        gap = (by_year(warm.amv, OND) - by_year(cold.amv, OND)).mean() / 2
        add_table(atlantic_effects(data, model), "amv", warm.sizes["run"], gap)
    if model in GROUPS:
        known = ice_effects(data, model, ice)
        for row in known[known.scale == "autumn"].itertuples():
            add(row.driver, "nao", row.physical, row.physical_error, np.inf)
    return pd.DataFrame(rows)


def compare_causes(data: Path, model: str, ice: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Regressions over all free-running winters, next to the experiments."""
    summer, autumn, winter = free_seasons(data, model)
    known = experiments(data, model, ice, autumn, winter)
    links_table, causes = [], []

    def compare(row, name, controls):
        x, y = autumn[row.driver], winter[row.target]
        unit = internal_sd(x) / internal_sd(y)
        slope, error, freedom = member_slope(x, y, controls)
        found = interval(slope * unit, error * unit, freedom)
        both = np.hypot(found["error"], row.error)
        joint = both**4 / (found["error"] ** 4 / freedom + row.error**4 / row.freedom)  # Welch.
        return {
            "model": model, "driver": row.driver, "target": row.target, "estimate": name,
            "experiment": row.effect, "experiment_error": row.error, **found,
            "p_differs": 2 * stats.t.sf(abs(found["effect"] - row.effect) / both, joint),
        }  # fmt: skip

    for row in known.itertuples():
        past = [autumn[row.target]]
        others = [autumn[name] for name in DRIVERS if name not in (row.driver, row.target)]
        for name, controls in (
            ("lagged regression", []),
            ("Granger", past),
            ("Granger, others controlled", past + others),
        ):
            links_table.append(compare(row, name, controls))
        if row.target != "nao":
            continue
        candidates = {
            "El Nino": autumn["nino34"],
            "Atlantic": autumn["amv"],
            "North Pacific pressure": autumn[PRESSURE],
            "Urals pressure": autumn["urals"],
            "ice last summer": summer[row.driver],
        }
        if row.driver == "Barents-Kara":
            candidates["rest of the Arctic"] = autumn["rest of the Arctic"]
        causes.append(compare(row, "none", past))
        causes += [compare(row, name, [*past, c]) for name, c in candidates.items()]
        causes.append(compare(row, "all", past + list(candidates.values())))
    return pd.DataFrame(links_table), pd.DataFrame(causes)


def causes_test(pool, data: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    ice = imposed_ice(data)
    every = [compare_causes(data, model, ice) for model in ALL_MODELS if model != "MIROC6"]
    links_table, causes = (pd.concat(tables) for tables in zip(*every, strict=True))
    rows = []
    for (driver, name), table in causes.groupby(["driver", "estimate"], sort=False):
        mean, error = weighted(table.effect, table.error)
        truth, truth_error = weighted(table.experiment, table.experiment_error)
        gap = abs(mean - truth) / np.hypot(error, truth_error)
        row = {"model": "average", "driver": driver, "target": "nao", "estimate": name}
        row |= {"experiment": truth, "experiment_error": truth_error} | interval(mean, error)
        rows.append(row | {"p_differs": 2 * stats.norm.sf(gap)})
    return {"causes_links": links_table, "causes": pd.concat([causes, pd.DataFrame(rows)])}


TESTS = {
    "slow": slow_test,
    "many": many_test,
    "warming": warming_test,
    "monthly": monthly_test,
    "causes": causes_test,
}

FIGURE_TABLES = ("slow", "warming", "monthly", "many_noise", "causes_links")


def failures_report(data: Path, outputs: Path, tests: list[str], workers: int = 16) -> None:
    """Run the tests and write one table each to outputs/why_*.csv."""
    for library in ("OMP", "OPENBLAS", "MKL"):  # The workers already fill the processor.
        os.environ[f"{library}_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(workers) as pool:
        for name in tests or TESTS:
            for table_name, table in TESTS[name](pool, data, outputs).items():
                table.to_csv(outputs / f"why_{table_name}.csv", index=False, float_format="%.4g")
            print(f"{name}: done", flush=True)
    if all((outputs / f"why_{name}.csv").exists() for name in FIGURE_TABLES):
        why_figure(outputs)
        right_figure(outputs)
