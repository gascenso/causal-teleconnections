"""Stream free-running large ensembles from public cloud archives and keep a compact copy.

Each output file holds one simulation, 1920-2014, monthly: the Arctic sea-ice field on the
model's own grid, its cell areas, and the climate indices.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xarray as xr
from cftime import num2date
from obstore.store import HTTPStore
from zarr.storage import ObjectStore

from teleconn.indices import box_mean, climate_indices

CESM2 = "https://ncar-cesm2-lens.s3.amazonaws.com/atm/monthly/cesm2LE-historical-cmip6-{}.zarr"
CESM2_RECENT = CESM2.replace("historical", "ssp370")
CMIP6 = "https://storage.googleapis.com/cmip6/"
# CMIP6 models with a free-running ensemble: institution, and the model variant to use.
# CanESM5 has two variants with slightly different climates. Its ice-removal runs use p2.
MODELS = {
    "IPSL-CM6A-LR": ("IPSL", "p1"),
    "EC-Earth3": ("EC-Earth-Consortium", "p1"),
    "CanESM5": ("CCCma", "p2"),
    "MIROC6": ("MIROC", "p1"),
    "CNRM-CM6-1": ("CNRM-CERFACS", "p1"),
}
# CMIP6 folders with each model's land percentage and ocean cell area.
FIXED = {
    "CESM2": {"sftlf": "CMIP/NCAR/CESM2/amip/r1i1p1f1/fx/sftlf/gn"},
    "IPSL-CM6A-LR": {
        "sftlf": "CMIP/IPSL/IPSL-CM6A-LR/1pctCO2/r1i1p1f1/fx/sftlf/gr",
        "areacello": "CMIP/IPSL/IPSL-CM6A-LR/1pctCO2/r1i1p1f1/Ofx/areacello/gn",
    },
    "EC-Earth3": {
        "sftlf": "CMIP/EC-Earth-Consortium/EC-Earth3/amip/r1i1p1f1/fx/sftlf/gr",
        "areacello": "CMIP/EC-Earth-Consortium/EC-Earth3/abrupt-4xCO2/r3i1p1f1/Ofx/areacello/gn",
    },
    "CanESM5": {
        "sftlf": "CMIP/CCCma/CanESM5/esm-piControl/r1i1p1f1/fx/sftlf/gn",
        "areacello": "CMIP/CCCma/CanESM5/esm-piControl/r1i1p1f1/Ofx/areacello/gn",
    },
    "MIROC6": {
        "sftlf": "CMIP/MIROC/MIROC6/historical/r6i1p1f1/fx/sftlf/gn",
        "areacello": "FAFMIP/MIROC/MIROC6/faf-water/r1i1p1f1/Ofx/areacello/gn",
    },
    "CNRM-CM6-1": {
        "sftlf": "CMIP/CNRM-CERFACS/CNRM-CM6-1/piControl/r1i1p1f2/fx/sftlf/gr",
        "areacello": "CMIP/CNRM-CERFACS/CNRM-CM6-1/1pctCO2/r1i1p1f2/Ofx/areacello/gn",
    },
}
VARIABLES = ("SImon/siconc", "Amon/ts", "Amon/psl")
MONTHS = pd.date_range("1920-01", "2014-12", freq="MS")
RECENT = pd.date_range("2015-01", "2026-12", freq="MS")  # From the scenario runs.
SOUTHERN_LIMIT = 45
EARTH_RADIUS = 6.371e6


def open_zarr(url: str) -> xr.Dataset:
    store = ObjectStore(HTTPStore.from_url(url), read_only=True)
    return xr.open_zarr(store, consolidated=True, chunks=None, decode_times=False)


def list_folders(prefix: str) -> list[str]:
    """List the sub-folders of a folder in the CMIP6 bucket. Long lists come in pages."""
    query = {"prefix": prefix.rstrip("/") + "/", "delimiter": "/", "maxResults": 1000}
    folders = []
    while True:
        url = f"https://storage.googleapis.com/storage/v1/b/cmip6/o?{urlencode(query)}"
        with urlopen(url) as response:
            page = json.load(response)
        folders += [p.rstrip("/") for p in page.get("prefixes", [])]
        if "nextPageToken" not in page:
            return folders
        query["pageToken"] = page["nextPageToken"]


def open_latest(prefix: str) -> xr.Dataset:
    """Open the newest version of a CMIP6 variable."""
    return open_zarr(CMIP6 + max(list_folders(prefix)))


def fixed_field(model: str, name: str) -> xr.DataArray:
    return open_latest(f"CMIP6/{FIXED[model][name]}")[name].load()


def coordinate(data: xr.Dataset, kind: str) -> np.ndarray:
    """Find the two-dimensional latitude or longitude, whatever the model calls it."""
    names = {"lat": ("nav_lat", "latitude", "lat"), "lon": ("nav_lon", "longitude", "lon")}
    return next(data[name].values for name in names[kind] if name in data)


def study_period(field: xr.DataArray) -> xr.DataArray:
    """Select 1920-2014 from a historical run covering 1850-2014.

    Some EC-Earth3 files also contain December 1849.
    """
    if field.sizes["time"] not in (165 * 12, 165 * 12 + 1):
        raise ValueError(f"Expected 1980 months, found {field.sizes['time']}")
    return field.isel(time=slice(-len(MONTHS), None)).load().assign_coords(time=MONTHS)


def recent_period(field: xr.DataArray) -> xr.DataArray:
    """Select 2015-2026 from a scenario run, which starts in January 2015."""
    clock = field.time.attrs
    first = num2date(field.time.values[0], clock["units"], clock.get("calendar", "standard"))
    if (first.year, first.month) != (2015, 1):
        raise ValueError(f"Expected a run from January 2015, found {first}")
    return field.isel(time=slice(0, len(RECENT))).load().assign_coords(time=RECENT)


def regular_cell_area(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """Cell areas (m2) of a regular grid whose first and last rows are centred on the poles."""
    middle = (lat.values[1:] + lat.values[:-1]) / 2
    edges = np.deg2rad(np.concatenate([[-90], middle, [90]]))
    band = 2 * np.pi * EARTH_RADIUS**2 * np.diff(np.sin(edges))
    return xr.DataArray(band / lon.size, dims="lat", coords={"lat": lat}).expand_dims(lon=lon)


def arctic_ice(ice: xr.DataArray, area: xr.DataArray, lat, lon) -> xr.Dataset:
    """Crop sea-ice fraction (time, y, x) and cell area to the Arctic."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    rows = np.flatnonzero((lat >= SOUTHERN_LIMIT).any(axis=1))
    rows = slice(rows.min(), rows.max() + 1)
    north = lat[rows] >= SOUTHERN_LIMIT
    values = np.where(north, ice.values[:, rows], np.nan).astype("float32")
    time = ice.time.values
    grid = {"lat": (("y", "x"), lat[rows]), "lon": (("y", "x"), lon[rows] % 360)}
    return xr.Dataset(
        {
            "ice": (("time", "y", "x"), values, {"units": "1", "long_name": "sea-ice fraction"}),
            "area": (("y", "x"), np.asarray(area)[rows].astype("float32"), {"units": "m2"}),
        },
        coords=grid | {"time": time},
    )


def cesm2_members() -> list[str]:
    return [str(name) for name in open_zarr(CESM2.format("PSL")).member_id.values]


def load_cesm2(member: str, recent: bool = False) -> xr.Dataset:
    archive, period = (CESM2_RECENT, recent_period) if recent else (CESM2, study_period)
    ice, ts, psl = (
        period(open_zarr(archive.format(name))[name].sel(member_id=member))
        for name in ("ICEFRAC", "TS", "PSL")
    )
    land = fixed_field("CESM2", "sftlf") / 100
    return cesm2_ice(ice).merge(climate_indices(ts, land, psl))


def cesm2_ice(ice: xr.DataArray) -> xr.Dataset:
    """Crop CESM2 ice, which is given on the regular atmosphere grid."""
    lat, lon = np.meshgrid(ice.lat, ice.lon, indexing="ij")
    area = regular_cell_area(ice.lat, ice.lon).transpose("lat", "lon")
    return arctic_ice(ice, area, lat, lon)


def cmip6_folder(model: str, recent: bool = False) -> str:
    activity, experiment = ("ScenarioMIP", "ssp245") if recent else ("CMIP", "historical")
    return f"CMIP6/{activity}/{MODELS[model][0]}/{model}/{experiment}"


def cmip6_members(model: str, recent: bool = False) -> list[str]:
    """Simulations that provide every variable."""
    _, variant = MODELS[model]
    runs = list_folders(cmip6_folder(model, recent))
    runs = [run for run in runs if f"{variant}f" in run.split("/")[-1]]
    with ThreadPoolExecutor(16) as pool:
        complete = pool.map(lambda run: all(list_folders(f"{run}/{v}") for v in VARIABLES), runs)
    return [run.split("/")[-1] for run, kept in zip(runs, complete, strict=True) if kept]


def load_cmip6(model: str, member: str, recent: bool = False) -> xr.Dataset:
    run, period = f"{cmip6_folder(model, recent)}/{member}", study_period
    if recent:
        period = recent_period
    # Folder names end in the grid label, which differs between models.
    native, ts, psl = (open_latest(list_folders(f"{run}/{name}")[0]) for name in VARIABLES)
    ice = period(native.siconc) / 100
    area = fixed_field(model, "areacello")
    arctic = arctic_ice(ice, area, coordinate(native, "lat"), coordinate(native, "lon"))
    land = fixed_field(model, "sftlf") / 100
    return arctic.merge(climate_indices(period(ts.ts), land, period(psl.psl)))


def members(model: str, recent: bool = False) -> list[str]:
    return cesm2_members() if model == "CESM2" else cmip6_members(model, recent)


def save_member(data: Path, model: str, member: str, recent: bool = False) -> None:
    """Write one compact simulation file, unless it already exists."""
    target = data / ("recent" if recent else "ensembles") / model / f"{member}.nc"
    if target.exists():
        return
    run = load_cesm2(member, recent) if model == "CESM2" else load_cmip6(model, member, recent)
    run.attrs = {"model": model, "member": member}
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    packed = {"dtype": "int16", "scale_factor": 1e-4, "_FillValue": -32768}
    run.to_netcdf(part, encoding={"ice": packed | {"zlib": True, "complevel": 4}})
    part.replace(target)


def load_pressure(model: str, member: str) -> xr.DataArray:
    if model == "CESM2":
        return study_period(open_zarr(CESM2.format("PSL")).PSL.sel(member_id=member))
    run = f"{cmip6_folder(model)}/{member}"
    return study_period(open_latest(list_folders(f"{run}/Amon/psl")[0]).psl)


def urals_pressure(data: Path, model: str, runs: list[str], workers: int = 6) -> np.ndarray:
    """Monthly pressure over the Urals (run, time) in hPa, streamed once and then kept."""
    path = data / "series" / f"{model}_urals.nc"
    if not path.exists():
        with ThreadPoolExecutor(workers) as pool:
            means = pool.map(lambda r: box_mean(load_pressure(model, r), "urals").values, runs)
            values = np.stack(list(means)) / 100
        xr.Dataset({"urals": (("run", "time"), values)}, {"run": runs}).to_netcdf(path)
        print(f"{model}: Urals pressure of {len(runs)} simulations", flush=True)
    return xr.load_dataset(path).urals.sel(run=runs).values


def save_ensemble(data: Path, model: str, recent: bool = False, workers: int = 4) -> None:
    """Keep 1920-2014, or 2015-2026 of the simulations whose earlier part is already here."""
    names = members(model, recent)
    if recent:
        names = [n for n in names if (data / "ensembles" / model / f"{n}.nc").exists()]
    print(f"{model}: {len(names)} simulations", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for count, _ in enumerate(
            pool.map(lambda m: save_member(data, model, m, recent), names), 1
        ):
            if count % 5 == 0 or count == len(names):
                print(f"{model}: {count}/{len(names)}", flush=True)
