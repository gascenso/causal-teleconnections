"""Experiments 1 and 3: apply every method to many simulated records.

`cross` records take the indices and the ice from different simulations, so a reported link is
a false alarm. `same` records come from one simulation. In `imposed` records the tropical
Pacific was prescribed, so nothing can have influenced it.
"""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import xarray as xr

from teleconn import methods
from teleconn.records import (
    COLUMN,
    INDICES,
    LAST_WINTER,
    MONTHS,
    RECORDS,
    TREATMENTS,
    Simulations,
    choose,
    cut,
    seasonal,
)
from teleconn.truth import JFM, by_year, eligible, internal_sd

KINDS = ("cross", "same", "imposed")
PRESSURE = "npi"
DRIVERS = [name for name in INDICES if name != "gmst"]
METHODS = [
    "same-season correlation",
    "lagged regression",
    "Granger",
    "transfer entropy, compact",
    "transfer entropy, manuscript",
    "information flow",
    "cross mapping",
    "PCMCI+",
    "PCMCI+, direction ignored",
]
SURROGATES = 200
SURROGATES_LONG = 100  # From 300 years.
EMBEDDING = 5
AUTUMN, WINTER, HALF_YEAR = COLUMN["autumn"], COLUMN["winter"], COLUMN["half-year"]


def links(targets: list[str]) -> list[tuple[str, str]]:
    """Every index with every ice region, and El Nino with pressure, in both directions."""
    pairs = [("nino34", PRESSURE)]
    pairs += [(index, region) for index in DRIVERS for region in targets if region != PRESSURE]
    return pairs + [(target, driver) for driver, target in pairs]


def load(data: Path, model: str) -> tuple[Simulations, Simulations | None, list[str]]:
    """Free-running and imposed-Pacific simulations, and the targets to test."""
    folder = data / "series"
    free = xr.load_dataset(folder / f"{model}_free.nc")
    recent = by_year(free.ice_area, JFM)[..., -75:]
    regions = free.region.values[eligible(free, internal_sd(recent))].tolist()
    values, names = seasonal(free)
    forced = values.mean(0)
    imposed = folder / f"{model}_pacemaker.nc"
    pacific = None
    if imposed.exists():
        nudged, _ = seasonal(xr.load_dataset(imposed))
        pacific = Simulations(nudged, forced[:, -nudged.shape[2] :], names)
    return Simulations(values, forced, names), pacific, [PRESSURE, *regions]


def apply_methods(rows, raw, names, targets, winters, treatment, rng) -> np.ndarray:
    """Strength and p-value (2, method, link) in one record of treated and untreated rows."""
    pairs = links(targets)
    out = np.full((2, len(METHODS), len(pairs)), np.nan)
    at = {name: i for i, name in enumerate(names)}
    rows = rows / rows.std(1, keepdims=True).clip(1e-12)
    raw = raw / raw.std(1, keepdims=True).clip(1e-12)
    surrogates = SURROGATES if rows.shape[1] < 300 else SURROGATES_LONG
    warming = raw[at["gmst"]][:, MONTHS]

    def by_simulation(name):
        return rows[at[name], :, HALF_YEAR].reshape(-1, winters)

    def history(series):
        """Each value with the four before it, newest last, within simulations."""
        windows = np.lib.stride_tricks.sliding_window_view(series, EMBEDDING, axis=1)
        return windows.reshape(-1, EMBEDDING)

    for column, (driver, target) in enumerate(pairs):
        x, y = rows[at[driver]], rows[at[target]]
        autumn, later, past = x[:, AUTUMN], y[:, WINTER], y[:, [AUTUMN]]
        out[:, 0, column] = methods.granger(x[:, WINTER], later)
        out[:, 1, column] = methods.granger(autumn, later)
        out[:, 2, column] = methods.granger(autumn, later, past)
        out[:, 3, column] = methods.transfer_entropy(
            autumn[:, None], later[:, None], past, surrogates, rng
        )
        # The manuscript conditions on global temperature instead of removing it first.
        monthly = raw if treatment == "global temperature" else rows
        x, y = monthly[at[driver]], monthly[at[target]]
        condition = y[:, MONTHS[-1:]]
        if treatment == "global temperature":
            condition = np.column_stack([condition, warming])
        out[:, 4, column] = methods.transfer_entropy(
            x[:, MONTHS], y[:, [WINTER]], condition, surrogates, rng
        )
        x, y = by_simulation(driver), by_simulation(target)
        out[:, 5, column] = methods.information_flow(
            x[:, :-1].ravel(), y[:, :-1].ravel(), y[:, 1:].ravel()
        )
        copies = [methods.phase_surrogates(s, surrogates, rng)[:, EMBEDDING - 1 :] for s in x]
        out[:, 6, column] = methods.cross_mapping(
            x[:, EMBEDDING - 1 :].ravel(), history(y), np.concatenate(copies, axis=1)
        )
    steps = [COLUMN[name] for name in ("summer", "autumn", "winter")]
    for target in targets:
        group = [*(DRIVERS if target != PRESSURE else DRIVERS[:2]), target]
        network = rows[[at[name] for name in group]][:, :, steps].transpose(1, 2, 0)
        arrows, any_link = methods.causal_network(network)
        for column, pair in enumerate(pairs):
            if target in pair:
                place = group.index(pair[0]), group.index(pair[1])
                out[:, 7, column] = arrows[:, *place]
                out[:, 8, column] = any_link[:, *place]
    return out


_shared = {}


def _start(data: Path, model: str) -> None:
    _shared["data"] = load(data, model)


def _work(kind: str, record: str, treatment: str, draws: list) -> np.ndarray:
    free, imposed, targets = _shared["data"]
    simulations, shape = imposed if kind == "imposed" else free, RECORDS[record]
    place = KINDS.index(kind), list(RECORDS).index(record), TREATMENTS.index(treatment)
    out = []
    for number, index_runs, other_runs in draws:
        rows, raw = (
            cut(simulations, shape, t, index_runs, other_runs) for t in (treatment, "none")
        )
        rng = np.random.default_rng([*place, number])
        names = simulations.variables
        out.append(apply_methods(rows, raw, names, targets, shape.winters, treatment, rng))
    return np.array(out)


def possible(kind: str, record: str, imposed: Simulations | None) -> bool:
    """The imposed runs share one Pacific history, so joining them adds little."""
    if kind != "imposed":
        return True
    shape = RECORDS[record]
    needed = shape.winters + LAST_WINTER - shape.last
    return imposed is not None and shape.simulations == 1 and needed <= imposed.values.shape[2]


def run_trials(data: Path, outputs: Path, model: str, records: list[str], workers: int) -> None:
    """Write one file per kind and record to outputs/trials/."""
    free, imposed, targets = load(data, model)
    pairs = links(targets)
    folder = outputs / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    for library in ("OMP", "OPENBLAS", "MKL"):  # The workers already fill the processor.
        os.environ[f"{library}_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(data, model)) as pool:
        for record, kind in product(records, KINDS):
            if not possible(kind, record, imposed):
                continue
            runs = len((imposed if kind == "imposed" else free).values)
            rng = np.random.default_rng([KINDS.index(kind), list(RECORDS).index(record)])
            chosen = choose(kind, RECORDS[record], runs, rng)
            draws = list(zip(range(len(chosen[0])), *chosen, strict=True))
            step = 10 if RECORDS[record].simulations == 1 else 1
            jobs = {
                pool.submit(_work, kind, record, name, draws[k : k + step]): (k, i)
                for i, name in enumerate(TREATMENTS)
                for k in range(0, len(draws), step)
            }
            shape = (len(draws), len(TREATMENTS), 2, len(METHODS), len(pairs))
            result = np.zeros(shape, "float32")
            for job in as_completed(jobs):
                k, i = jobs[job]
                result[k : k + step, i] = job.result()
            save(folder / f"{model}_{kind}_{record}.nc", result, pairs, *chosen)
            print(f"{model} {kind} {record}: {len(draws)} records", flush=True)


def save(path, result, pairs, index_runs, other_runs) -> None:
    dims = ("draw", "treatment", "method", "link")
    xr.Dataset(
        {
            "strength": (dims, result[:, :, 0]),
            "p": (dims, result[:, :, 1]),
            "index_run": (("draw", "position"), index_runs),
            "other_run": (("draw", "position"), other_runs),
        },
        {
            "treatment": list(TREATMENTS),
            "method": METHODS,
            "driver": ("link", [a for a, _ in pairs]),
            "target": ("link", [b for _, b in pairs]),
        },
    ).to_netcdf(path)
