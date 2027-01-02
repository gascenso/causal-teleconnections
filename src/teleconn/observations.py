"""Observed climate indices and regional sea ice, in the same form as a simulation.

The sources change every month, so the reduced series are kept in data/observations.csv.
"""

import gzip
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import xarray as xr

from teleconn.ensembles import SOUTHERN_LIMIT, regular_cell_area
from teleconn.indices import box_mean, nao_index
from teleconn.regions import NAMES, region_masks

NSIDC = "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/"
SOURCES = {
    "satellite_ice.nc": NSIDC + "north/aggregate/sic_psn25_197811-202611_v06r00.nc",
    "satellite_grid.nc": NSIDC + "ancillary/G02202-ancillary-psn25-v06r00.nc",
    "hadisst_ice.nc.gz": "https://www.metoffice.gov.uk/hadobs/hadisst/data/HadISST_ice.nc.gz",
    "ersst.nc": "ftp://ftp2.psl.noaa.gov/Datasets/noaa.ersst.v5/sst.mnmean.nc",
    "gistemp.csv": "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv",
}
JRA3Q = (
    "https://osdf-director.osg-htc.org/ncar/gdex/d640002/anl_surf125/{0:%Y%m}/"
    "jra3q-ms-mn.anl_surf125.0_3_1.prmsl-msl-an-ll125-mn.{0:%Y%m}0100_{0:%Y%m}{1}18.nc"
)
MONTHS = pd.date_range("1950-01", "2026-11", freq="MS")
INDICES = ["nino34", "amv", "gmst", "npi", "nao"]
ICE = ("satellite", "hadisst")
ATTEMPTS = 6
NETCDF = (b"\x89HDF", b"CDF\x01", b"CDF\x02", b"CDF\x05")  # First bytes of a file.


def get(url: str, path: Path) -> None:
    """Download one file unless it is already here."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(ATTEMPTS):
        try:
            request = Request(url, headers={"User-Agent": "teleconn"})
            with urlopen(request, timeout=60) as response, part.open("wb") as file:
                shutil.copyfileobj(response, file, 1 << 20)
                size = response.headers.get("Content-Length")
            with part.open("rb") as file:
                start = file.read(4)
            if size and part.stat().st_size != int(size):
                raise OSError(f"{url}: connection closed early")
            if path.suffix == ".nc" and start not in NETCDF:
                raise OSError(f"{url}: not a NetCDF file")
            part.replace(path)
            return
        except OSError:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)


def fetch(folder: Path, workers: int = 8) -> None:
    wanted = {folder / name: url for name, url in SOURCES.items()}
    for month in MONTHS:
        wanted[folder / "pressure" / f"{month:%Y%m}.nc"] = JRA3Q.format(month, month.daysinmonth)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, wanted.values(), wanted))


def polar_cell_area(lat: np.ndarray) -> np.ndarray:
    """True area (m2) of cells on the 25 km polar stereographic grid, exact at 70 degrees north."""
    stretch = (1 + np.sin(np.deg2rad(70))) / (1 + np.sin(np.deg2rad(lat)))
    return (25000 / stretch) ** 2


def fill_gaps(area: np.ndarray) -> np.ndarray:
    """Fill missing months (time, region) from the neighbouring anomalies. Time starts anywhere."""
    table = pd.DataFrame(area)
    calendar = table.groupby(np.arange(len(table)) % 12).transform("mean")
    return (calendar + (table - calendar).interpolate()).values


def regional_area(ice: np.ndarray, cell: np.ndarray, lat, lon) -> np.ndarray:
    """Ice area (time, region) in million km2. Months without any data stay missing."""
    weights = (region_masks(lat, lon) * cell).reshape(len(NAMES), -1) / 1e12
    area = np.nan_to_num(ice).reshape(len(ice), -1) @ weights.T
    area[np.isnan(ice).all((1, 2))] = np.nan
    return area


def satellite_ice(folder: Path) -> pd.DataFrame:
    with xr.open_dataset(folder / "satellite_grid.nc") as grid:
        lat, lon = grid.latitude.values, grid.longitude.values
        sea = grid.surface_type.values == 50
    with xr.open_dataset(folder / "satellite_ice.nc") as data:
        ice = np.where(sea, data.cdr_seaice_conc_monthly.values, np.nan)
        months = pd.DatetimeIndex(data.time.values)
    area = regional_area(ice, polar_cell_area(lat) * (lat >= SOUTHERN_LIMIT), lat, lon)
    return pd.DataFrame(fill_gaps(area), months, NAMES)


def hadisst_ice(folder: Path) -> pd.DataFrame:
    path = folder / "hadisst_ice.nc"
    if not path.exists():
        with gzip.open(folder / "hadisst_ice.nc.gz") as packed, path.open("wb") as file:
            shutil.copyfileobj(packed, file)
    with xr.open_dataset(path) as data:
        ice = data.sic.rename(latitude="lat", longitude="lon").sortby("lat")
        ice = ice.sel(lat=slice(SOUTHERN_LIMIT, 90), time=slice("1950", "2026")).load()
        cell = regular_cell_area(data.latitude.sortby("latitude").rename(latitude="lat"), ice.lon)
    cell = cell.transpose("lat", "lon").sel(lat=ice.lat).values
    lat, lon = np.meshgrid(ice.lat, ice.lon, indexing="ij")
    months = pd.DatetimeIndex(ice.time.values).to_period("M").to_timestamp()
    return pd.DataFrame(fill_gaps(regional_area(ice.values, cell, lat, lon)), months, NAMES)


def climate(folder: Path) -> pd.DataFrame:
    """The indices, with the definitions used for the simulations."""
    with xr.open_dataset(folder / "ersst.nc") as data:
        sst = data.sst.sel(time=slice("1950", "2026")).load()
    table = pd.DataFrame(index=pd.DatetimeIndex(sst.time.values))
    table["nino34"], table["amv"] = box_mean(sst, "nino34").values, box_mean(sst, "amv").values
    warming = pd.read_csv(folder / "gistemp.csv", skiprows=1, na_values="***", index_col="Year")
    warming = warming.iloc[:, :12].stack()
    years, names = (warming.index.get_level_values(level) for level in (0, 1))
    warming.index = pd.to_datetime([f"{y} {n}" for y, n in zip(years, names, strict=True)],
                                   format="%Y %b")  # fmt: skip
    table["gmst"] = warming
    pressure = []
    for month in MONTHS:
        with xr.open_dataset(folder / "pressure" / f"{month:%Y%m}.nc") as data:
            field = data["prmsl-msl-an-ll125-mn"].isel(time=0).load() / 100
        boxes = (box_mean(field, name).item() for name in ("north_pacific", "urals"))
        pressure.append((*boxes, nao_index(field).item()))
    table[["npi", "urals", "nao"]] = pd.DataFrame(pressure, MONTHS)
    return table


def save_observations(data: Path) -> None:
    folder = data / "raw" / "observations"
    fetch(folder)
    ice = [t.add_prefix(f"{n} ") for n, t in zip(ICE, (satellite_ice(folder), hadisst_ice(folder)),
                                                 strict=True)]  # fmt: skip
    table = pd.concat([climate(folder), *ice], axis=1).reindex(MONTHS)
    table.to_csv(data / "observations.csv", index_label="month", float_format="%.5f")


def load_observations(data: Path, ice: str) -> xr.Dataset:
    """The observations as a simulation with one run, in whole years up to 2026."""
    table = pd.read_csv(data / "observations.csv", index_col="month", parse_dates=True)
    months = pd.date_range(f"{1979 if ice == 'satellite' else 1950}-01", "2026-12", freq="MS")
    table = table.reindex(months)
    variables = {name: (("run", "time"), table[name].values[None]) for name in INDICES}
    area = table[[f"{ice} {name}" for name in NAMES]].values[None]
    variables["ice_area"] = (("run", "time", "region"), area)
    return xr.Dataset(variables, {"run": ["observed"], "time": months, "region": NAMES})
