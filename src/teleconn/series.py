"""Reduce every simulation to monthly series: ice area by region, and climate indices."""

import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from teleconn.ensembles import MODELS, arctic_ice, cesm2_ice, coordinate, fixed_field
from teleconn.indices import climate_indices
from teleconn.regions import NAMES, region_masks

Runs = Iterator[tuple[str, xr.Dataset]]


def read(paths: list[Path], name: str, start: str) -> xr.DataArray:
    """Join consecutive files of one variable and stamp months from `start`.

    Stamps are rebuilt because CESM2 dates each month at its end.
    """
    parts = []
    for path in sorted(paths):
        with xr.open_dataset(path, decode_times=False) as data:
            parts.append(data[name].load())
    joined = xr.concat(parts, "time", coords="minimal", compat="override")
    months = pd.date_range(start, periods=joined.sizes["time"], freq="MS")
    return joined.assign_coords(time=months)


def free_running(data: Path, model: str, folder: str = "ensembles") -> Runs:
    for path in sorted((data / folder / model).glob("*.nc")):
        with xr.open_dataset(path) as run:
            yield path.stem, run.load()


def cesm2_pacemaker(data: Path) -> Runs:
    folder = data / "raw" / "cesm2_pacemaker"
    land = fixed_field("CESM2", "sftlf") / 100
    for number in range(1, 11):
        ice, ts, psl = (
            read(list(folder.glob(f"*.{number:03d}.cam.h0.{name}.*.nc")), name, "1930-01")
            for name in ("ICEFRAC", "TS", "PSL")
        )
        yield f"{number:03d}", cesm2_ice(ice).merge(climate_indices(ts, land, psl))


def dcpp(data: Path, group: str, model: str, experiment: str, start: str) -> Runs:
    """Runs of one CMIP6 DCPP experiment. The Atlantic experiments come without pressure."""
    folder = data / "raw" / group
    land, area = fixed_field(model, "sftlf") / 100, fixed_field(model, "areacello")
    files = list(folder.glob(f"*_{experiment}_*.nc"))
    runs = {re.search(r"_(?:s\d+-)?(r\d+i\d+p\d+f\d+)_", path.name)[1] for path in files}
    for run in sorted(runs, key=lambda name: int(name[1 : name.index("i")])):
        mine = [path for path in files if re.search(rf"[_-]{run}_", path.name)]
        by_name = {
            name: [path for path in mine if path.name.startswith(f"{name}_")]
            for name in ("siconc", "ts", "psl")
        }
        with xr.open_dataset(by_name["siconc"][0], decode_times=False) as grid:
            lat, lon = coordinate(grid, "lat"), coordinate(grid, "lon")
        ice = arctic_ice(read(by_name["siconc"], "siconc", start) / 100, area, lat, lon)
        psl = read(by_name["psl"], "psl", start) if by_name["psl"] else None
        yield run, ice.merge(climate_indices(read(by_name["ts"], "ts", start), land, psl))


IPSL, ECEARTH = "IPSL-CM6A-LR", "EC-Earth3"
EXPERIMENTS = {
    **{
        f"{model}_free": (model, partial(free_running, model=model)) for model in ("CESM2", *MODELS)
    },
    **{
        f"{model}_recent": (model, partial(free_running, model=model, folder="recent"))
        for model in ("CESM2", *MODELS)
    },
    "CESM2_pacemaker": ("CESM2", cesm2_pacemaker),
    "IPSL-CM6A-LR_pacemaker": (
        IPSL,
        lambda data: dcpp(data, "ipsl_pacemaker", IPSL, "dcppC-pac-pacemaker", "1920-01"),
    ),
    "IPSL-CM6A-LR_warm": (
        IPSL,
        lambda data: dcpp(data, "ipsl_atlantic", IPSL, "dcppC-amv-pos", "1850-01"),
    ),
    "IPSL-CM6A-LR_cold": (
        IPSL,
        lambda data: dcpp(data, "ipsl_atlantic", IPSL, "dcppC-amv-neg", "1850-01"),
    ),
    "EC-Earth3_warm": (
        ECEARTH,
        lambda data: dcpp(data, "ecearth_atlantic", ECEARTH, "dcppC-amv-pos", "1850-01"),
    ),
    "EC-Earth3_cold": (
        ECEARTH,
        lambda data: dcpp(data, "ecearth_atlantic", ECEARTH, "dcppC-amv-neg", "1850-01"),
    ),
}


def ocean_fraction(model: str, run: xr.Dataset) -> np.ndarray:
    """Share of each Arctic cell that is sea. CESM2 ice is on a grid that includes land."""
    if model == "CESM2":
        land = fixed_field("CESM2", "sftlf") / 100
        return 1 - land.sel(lat=run.lat.values[:, 0], method="nearest").values
    return np.isfinite(run.ice.values[0]).astype(float)


def reduce_run(run: xr.Dataset, masks: np.ndarray) -> xr.Dataset:
    """Ice area by region (million km2) next to the climate indices."""
    area = np.nan_to_num(run.area.values)  # Some models leave land blank.
    weights = (masks * area).reshape(len(masks), -1) / 1e12
    ice = np.nan_to_num(run.ice.values).reshape(run.sizes["time"], -1) @ weights.T
    reduced = run.drop_vars(["ice", "area", "lat", "lon"])
    return reduced.assign(ice_area=(("time", "region"), ice)).assign_coords(region=NAMES)


def save_series(data: Path, experiment: str) -> None:
    """Write one file with all runs of an experiment."""
    model, runs = EXPERIMENTS[experiment]
    reduced, names, masks = [], [], None
    for name, run in runs(data):
        if masks is None:
            masks = region_masks(run.lat.values, run.lon.values)
            sea = ocean_fraction(model, run) * run.area.values / 1e12
            ocean = (masks * np.nan_to_num(sea)).sum((1, 2))
        reduced.append(reduce_run(run, masks))
        names.append(name)
    joined = xr.concat(reduced, pd.Index(names, name="run"))
    joined["ocean_area"] = ("region", ocean)
    joined.attrs = {"model": model, "experiment": experiment, "ice_area_units": "million km2"}
    target = data / "series" / f"{experiment}.nc"
    target.parent.mkdir(exist_ok=True)
    joined.to_netcdf(target)
    print(f"{experiment}: {len(names)} runs, {joined.sizes['time']} months", flush=True)
