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
from obstore.store import HTTPStore
from zarr.storage import ObjectStore

from teleconn.indices import climate_indices

CESM2 = "https://ncar-cesm2-lens.s3.amazonaws.com/atm/monthly/cesm2LE-historical-cmip6-{}.zarr"
CMIP6 = "https://storage.googleapis.com/cmip6/"
# CMIP6 models with a free-running ensemble, and their institutions.
MODELS = {"IPSL-CM6A-LR": "IPSL"}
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
}
MONTHS = pd.date_range("1920-01", "2014-12", freq="MS")
SOUTHERN_LIMIT = 45
EARTH_RADIUS = 6.371e6


def open_zarr(url: str) -> xr.Dataset:
    store = ObjectStore(HTTPStore.from_url(url), read_only=True)
    return xr.open_zarr(store, consolidated=True, chunks=None, decode_times=False)


def list_folders(prefix: str) -> list[str]:
    """List the sub-folders of a folder in the CMIP6 bucket."""
    query = urlencode({"prefix": prefix.rstrip("/") + "/", "delimiter": "/", "maxResults": 1000})
    with urlopen(f"https://storage.googleapis.com/storage/v1/b/cmip6/o?{query}") as response:
        return [p.rstrip("/") for p in json.load(response).get("prefixes", [])]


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
    """Select 1920-2014 from a historical run, which always covers 1850-2014."""
    if field.sizes["time"] != 165 * 12:
        raise ValueError(f"Expected 1980 months, found {field.sizes['time']}")
    return field.isel(time=slice(-len(MONTHS), None)).load().assign_coords(time=MONTHS)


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


def load_cesm2(member: str) -> xr.Dataset:
    index = cesm2_members().index(member)
    ice, ts, psl = (
        study_period(open_zarr(CESM2.format(name))[name].isel(member_id=index))
        for name in ("ICEFRAC", "TS", "PSL")
    )
    land = fixed_field("CESM2", "sftlf") / 100
    return cesm2_ice(ice).merge(climate_indices(ts, land, psl))


def cesm2_ice(ice: xr.DataArray) -> xr.Dataset:
    """Crop CESM2 ice, which is given on the regular atmosphere grid."""
    lat, lon = np.meshgrid(ice.lat, ice.lon, indexing="ij")
    area = regular_cell_area(ice.lat, ice.lon).transpose("lat", "lon")
    return arctic_ice(ice, area, lat, lon)


def cmip6_members(model: str) -> list[str]:
    runs = list_folders(f"CMIP6/CMIP/{MODELS[model]}/{model}/historical")
    return [run.split("/")[-1] for run in runs]


def load_cmip6(model: str, member: str) -> xr.Dataset:
    run = f"CMIP6/CMIP/{MODELS[model]}/{model}/historical/{member}"
    # Folder names end in the grid label, which differs between models.
    native = open_latest(list_folders(f"{run}/SImon/siconc")[0])
    ts, psl = (
        study_period(open_latest(list_folders(f"{run}/Amon/{name}")[0])[name])
        for name in ("ts", "psl")
    )
    ice = study_period(native.siconc) / 100
    area = fixed_field(model, "areacello")
    arctic = arctic_ice(ice, area, coordinate(native, "lat"), coordinate(native, "lon"))
    return arctic.merge(climate_indices(ts, fixed_field(model, "sftlf") / 100, psl))


def members(model: str) -> list[str]:
    return cesm2_members() if model == "CESM2" else cmip6_members(model)


def save_member(data: Path, model: str, member: str) -> None:
    """Write one compact simulation file, unless it already exists."""
    target = data / "ensembles" / model / f"{member}.nc"
    if target.exists():
        return
    run = load_cesm2(member) if model == "CESM2" else load_cmip6(model, member)
    run.attrs = {"model": model, "member": member}
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    packed = {"dtype": "int16", "scale_factor": 1e-4, "_FillValue": -32768}
    run.to_netcdf(part, encoding={"ice": packed | {"zlib": True, "complevel": 4}})
    part.replace(target)


def save_ensemble(data: Path, model: str, workers: int = 4) -> None:
    names = members(model)
    print(f"{model}: {len(names)} simulations", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for count, _ in enumerate(pool.map(lambda m: save_member(data, model, m), names), 1):
            if count % 5 == 0 or count == len(names):
                print(f"{model}: {count}/{len(names)}", flush=True)
