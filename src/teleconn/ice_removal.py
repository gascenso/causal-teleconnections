"""Experiment 2 for sea ice: what does the ice do to the winter NAO, and which methods agree?

Each run covers one year with an imposed ice cover: today's, reduced or pre-industrial.
The choices made here are fixed in docs/research_plan.md, section 3.10.
"""

import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from teleconn.ensembles import SOUTHERN_LIMIT, fixed_field, regular_cell_area
from teleconn.indices import box_mean, nao_index
from teleconn.records import RECORDS
from teleconn.regions import NAMES, region_masks
from teleconn.scores import THRESHOLD, frame, open_trials, rates
from teleconn.truth import JFM, OND, by_year, internal_sd, label, mean_interval

GROUPS = {
    "CESM2": "cesm2",
    "IPSL-CM6A-LR": "ipsl",
    "EC-Earth3": "ecearth",
    "CanESM5": "canesm",
    "CNRM-CM6-1": "cnrm",
}
TODAY, LESS, MORE = "pdSST-pdSIC", "pdSST-futArcSIC", "pdSST-piArcSIC"
LESS_BARENTS_KARA = "pdSST-futBKSeasSIC"
ICE_FIELDS = {TODAY: "present", LESS: "fut2CArctic", MORE: "piArctic"}
ICE_FIELDS[LESS_BARENTS_KARA] = "fut2CBKSeas"
DRIVERS = {"Whole Arctic": (LESS, MORE), "Barents-Kara": (LESS_BARENTS_KARA,)}
WARMS = {"Whole Arctic": "arctic_land", "Barents-Kara": "barents_kara"}  # The control.
SCALES = {"autumn": OND, "winter": JFM}
STUDY_WINTERS = 75  # 1940-2014.
# Runs end in May, so these are places among the last 12 months.
DEC_FEB, JAN_MAR = slice(6, 9), slice(7, 10)


def imposed_ice(data: Path) -> pd.DataFrame:
    """Ice area (million km2) given to the models: one row per experiment, scale and region."""
    rows = {}
    for experiment, name in ICE_FIELDS.items():
        path = next((data / "raw" / "ice_removal_forcing").glob(f"*UCI-{name}-1-0_*.nc"))
        ice = xr.load_dataset(path, decode_times=False).siconc
        lat, lon = np.meshgrid(ice.lat, ice.lon, indexing="ij")
        # The fields continue faintly over land, so weight by the share of sea in each cell.
        land = fixed_field("CESM2", "sftlf") / 100
        around = xr.concat([land, land.isel(lon=[0]).assign_coords(lon=[360.0])], "lon")
        sea = 1 - around.interp(lat=ice.lat, lon=ice.lon).values
        area = sea * regular_cell_area(ice.lat, ice.lon).transpose("lat", "lon").values / 1e12
        masks = region_masks(lat, lon) & (lat >= SOUTHERN_LIMIT)
        monthly = np.einsum("myx,ryx->mr", ice.values, masks * area)
        for scale, months in SCALES.items():
            rows[experiment, scale] = monthly[months].mean(0)
    return pd.DataFrame.from_dict(rows, orient="index", columns=NAMES)


def read_run(path: Path, land: xr.DataArray) -> dict:
    """Winter means of one file: the NAO (hPa), or temperatures (K) for the control."""
    variable, experiment, run = re.match(
        r"(psl|ts)_Amon_[^_]+_(\w+-\w+)_(r\d+i\d+p\d+f\d+)_", path.name
    ).groups()
    if not path.stem.endswith("05"):
        raise ValueError(f"{path.name} does not end in May")
    with xr.open_dataset(path, decode_times=False) as file:
        field = file[variable].isel(time=slice(-12, None)).load()
    place = {"experiment": experiment, "run": run}
    if variable == "psl":
        nao = nao_index(field / 100).values
        return place | {"nao": nao[JAN_MAR].mean(), "nao_dec_feb": nao[DEC_FEB].mean()}
    field = field.isel(time=JAN_MAR).mean("time")
    mostly_land = xr.DataArray(land.values >= 0.5, dims=field.dims, coords=field.coords)
    return place | {
        "arctic_land": box_mean(field, "arctic", mostly_land).item(),
        "barents_kara": box_mean(field, "barents_kara").item(),
    }


def save_runs(data: Path, model: str, pool: ProcessPoolExecutor) -> None:
    """Write one row per run to data/series/."""
    land = fixed_field(model, "sftlf") / 100
    files = sorted((data / "raw" / f"ice_removal_{GROUPS[model]}").glob("*.nc"))
    table = pd.DataFrame(pool.map(partial(read_run, land=land), files, chunksize=10))
    table = table.groupby(["experiment", "run"]).first().reset_index()
    table["batch"] = table.run.str.extract(r"(i\d+)")
    table.to_csv(data / "series" / f"{model}_ice_removal.csv", index=False)


def fit(y: np.ndarray, x: np.ndarray, batch: np.ndarray) -> tuple[float, float, int]:
    """Slope of y on x, its standard error and degrees of freedom. Each batch has its mean.

    If x has several columns, the slope is that of the first, given the others.
    """
    design = np.column_stack([x, *(batch == name for name in np.unique(batch))]).astype(float)
    inverse = np.linalg.inv(design.T @ design)
    weights = inverse @ (design.T @ y)
    rest, freedom = y - design @ weights, len(y) - design.shape[1]
    return weights[0], np.sqrt(rest @ rest / freedom * inverse[0, 0]), freedom


def interval(mean, error, freedom=np.inf) -> dict:
    half = stats.t.ppf(0.975, freedom) * error
    p = 2 * stats.t.sf(np.abs(mean / error), freedom)
    return {"effect": mean, "error": error, "low": mean - half, "high": mean + half, "p": p}


def slope_on_ice(runs, ice, driver, scale, changed=None, index="nao") -> tuple:
    """Change of the NAO (hPa) per million km2 of ice, from today's and the changed runs."""
    used = runs[runs.experiment.isin((TODAY, *(changed or DRIVERS[driver])))].dropna(subset=index)
    x = ice[driver].loc[[(name, scale) for name in used.experiment]].values
    return fit(used[index].values, x, used.batch.values)


def typical_changes(data: Path, model: str) -> tuple[pd.DataFrame, float]:
    """Yearly standard deviations of the ice, by scale and region, and of the winter NAO."""
    free = xr.load_dataset(data / "series" / f"{model}_free.nc")
    ice = {
        scale: internal_sd(by_year(free.ice_area, months)[..., -STUDY_WINTERS:])
        for scale, months in SCALES.items()
    }
    nao = internal_sd(by_year(free.nao, JFM)[..., -STUDY_WINTERS:])
    return pd.DataFrame(ice, index=free.region.values), float(nao)


def add_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Label the drivers of one model. Negligible must hold on both scales."""
    table = table.reset_index(drop=True)
    for _, rows in table.groupby("scale"):
        table.loc[rows.index, "label"] = label(rows.low.values, rows.high.values, rows.p.values)
    small = (table.label != "negligible").groupby(table.driver).transform("sum") == 0
    table.loc[(table.label == "negligible") & ~small, "label"] = "undetermined"
    return table


def ice_effects(data: Path, model: str, ice: pd.DataFrame) -> pd.DataFrame:
    """Effect on the winter NAO in standard deviations per standard deviation of ice."""
    runs = pd.read_csv(data / "series" / f"{model}_ice_removal.csv")
    sd_ice, sd_nao = typical_changes(data, model)
    rows = []
    for driver, changed in DRIVERS.items():
        if not runs.experiment.isin(changed).any():
            continue
        for scale in SCALES:
            slope, error, freedom = slope_on_ice(runs, ice, driver, scale)
            unit = sd_ice.loc[driver, scale] / sd_nao
            rows.append(
                {"model": model, "driver": driver, "scale": scale}
                | interval(slope * unit, error * unit, freedom)
                | {"physical": slope, "physical_error": error}
            )
    return add_labels(pd.DataFrame(rows))


def average(effects: pd.DataFrame) -> pd.DataFrame:
    """Precision-weighted mean over the models, and whether the models differ (p_differ)."""
    rows = []
    for (driver, scale), table in effects.groupby(["driver", "scale"], sort=False):
        row = {"model": "average", "driver": driver, "scale": scale}
        for mean, error in (("physical", "physical_error"), ("effect", "error")):
            weight = 1 / table[error] ** 2
            row[mean] = (weight * table[mean]).sum() / weight.sum()
            row[error] = weight.sum() ** -0.5
        spread = (weight * (table.effect - row["effect"]) ** 2).sum()
        row |= interval(row["effect"], row["error"])
        rows.append(row | {"p_differ": stats.chi2.sf(spread, len(table) - 1)})
    return add_labels(pd.DataFrame(rows))


def checks(data: Path, model: str, ice: pd.DataFrame) -> pd.DataFrame:
    """The control, and other ways to measure the response. All in units of the variable."""
    runs, rows = pd.read_csv(data / "series" / f"{model}_ice_removal.csv"), []

    def add(name, driver, changed, index, step):
        slope, error, freedom = slope_on_ice(runs, ice, driver, "winter", (changed,), index)
        row = {"model": model, "check": name, "driver": driver}
        rows.append(row | interval(slope * step, error * abs(step), freedom))

    def change(experiment, driver):
        return ice.loc[(experiment, "winter"), driver] - ice.loc[(TODAY, "winter"), driver]

    for driver, experiments in DRIVERS.items():
        for changed in experiments:
            if (runs.experiment == changed).any():
                step = change(changed, driver)
                add(f"warming, {changed}", driver, changed, WARMS[driver], step)
                add(f"NAO January-March, {changed}", driver, changed, "nao", step)
                add(f"NAO December-February, {changed}", driver, changed, "nao_dec_feb", step)
    if runs.experiment.isin(DRIVERS["Whole Arctic"]).groupby(runs.experiment).any().sum() == 2:
        used = runs[runs.experiment.isin((TODAY, LESS, MORE))]
        x = ice["Whole Arctic"].loc[[(name, "winter") for name in used.experiment]].values
        extra = (x - ice.loc[(TODAY, "winter"), "Whole Arctic"]).clip(0)  # Zero unless more ice.
        bend = fit(used.nao.values, np.column_stack([extra, x]), used.batch.values)
        row = {"model": model, "check": "slope with more ice minus slope with less ice"}
        rows.append(row | {"driver": "Whole Arctic"} | interval(*bend))
    return pd.DataFrame(rows)


def regression(data: Path, model: str) -> pd.DataFrame:
    """Link between ice and winter NAO over all free-running winters, per standard deviation."""
    free = xr.load_dataset(data / "series" / f"{model}_free.nc")
    free = free - free.mean("run")
    ice, later_ice = by_year(free.ice_area, OND)[..., :-1], by_year(free.ice_area, JFM)[..., 1:]
    past, nao = by_year(free.nao, OND)[..., :-1], by_year(free.nao, JFM)[..., 1:]
    ice, later_ice, past, nao = (v[..., -STUDY_WINTERS:] for v in (ice, later_ice, past, nao))
    sd_ice, sd_nao = typical_changes(data, model)
    rows = []
    for driver in DRIVERS:
        place = list(free.region.values).index(driver)
        for name, x, control in (
            ("lagged regression", ice, None),
            ("Granger", ice, past),
            ("same-season regression", later_ice, None),
        ):
            slopes = []
            for run in range(len(nao)):
                columns = [x[run, place], np.ones(STUDY_WINTERS)]
                columns += [] if control is None else [control[run]]
                design = np.column_stack(columns)
                slopes.append(np.linalg.lstsq(design, nao[run], rcond=None)[0][0])
            scale = "winter" if x is later_ice else "autumn"
            unit = sd_ice.loc[driver, scale] / sd_nao
            mean, low, high, p = mean_interval(np.array(slopes) * unit)
            rows.append({"model": model, "driver": driver, "estimate": name, "scale": scale,
                         "effect": mean, "low": low, "high": high, "p": p})  # fmt: skip
    return pd.DataFrame(rows)


def justified_rate(size: float, years: int) -> float:
    """Chance that a t-test finds a correlation of this size in so many years."""
    limit = stats.t.ppf(1 - THRESHOLD / 2, years - 2)
    shift = size * np.sqrt(years / (1 - size**2))
    return stats.nct.sf(limit, years - 2, shift) + stats.nct.cdf(-limit, years - 2, shift)


def reported(outputs: Path, model: str, effects: pd.DataFrame) -> pd.DataFrame:
    """How often each method reports "ice -> NAO", in one simulation and in unrelated pairs."""
    runs = open_trials(outputs, model, "same", "45").sizes["draw"]  # Uses each simulation once.
    tables = []
    for record, shape in RECORDS.items():
        pair = []
        for kind in ("same", "cross"):
            trials = open_trials(outputs, model, kind, record)
            wanted = (trials.target == "nao") & trials.driver.isin(list(DRIVERS))
            trials = trials.isel(link=np.flatnonzero(wanted))
            drivers = pd.Index(trials.driver.values, name="driver")
            share, low, high = rates(trials.p.values < THRESHOLD, trials, kind, runs)
            values = {kind: share, f"{kind}_low": low, f"{kind}_high": high}
            if kind == "same":
                values["positive"] = (trials.strength.values > 0).mean(0)
            pair.append(frame(values, trials, drivers))
        table = pair[0].merge(pair[1])
        tables.append(table.assign(record=record, years=shape.winters * shape.simulations))
    table = pd.concat(tables).assign(model=model)
    furthest = effects[["low", "high"]].abs().max(axis=1).groupby(effects.driver).max()
    table = table[table.driver.isin(furthest.index)]
    table["justified"] = [
        justified_rate(furthest[row.driver], row.years) for row in table.itertuples()
    ]
    table["over_reports"] = table.same_low > np.maximum(0.075, table.justified)
    return table


def ice_report(data: Path, outputs: Path) -> None:
    """Write the effects, checks, regressions and reported links to outputs/."""
    with ProcessPoolExecutor(12) as pool:
        for model in GROUPS:
            if not (data / "series" / f"{model}_ice_removal.csv").exists():
                save_runs(data, model, pool)
    ice = imposed_ice(data)
    effects = [ice_effects(data, model, ice) for model in GROUPS]
    tables = {
        "effects": pd.concat([*effects, average(pd.concat(effects))]),
        "checks": pd.concat([checks(data, model, ice) for model in GROUPS]),
        "regression": pd.concat([regression(data, model) for model in GROUPS]),
        "reported": pd.concat(
            [reported(outputs, m, e) for m, e in zip(GROUPS, effects, strict=True)]
        ),
    }
    for name, table in tables.items():
        table.to_csv(outputs / f"ice_{name}.csv", index=False, float_format="%.4g")
        if name != "reported":
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
