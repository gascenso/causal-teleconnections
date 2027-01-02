"""Climate indices from monthly surface temperature (K) and sea-level pressure (Pa)."""

import numpy as np
import xarray as xr

# South, north, west, east; longitudes run from 0 to 360.
BOXES = {
    "nino34": (-5, 5, 190, 240),
    "amv": (0, 60, 280, 360),
    "north_pacific": (30, 65, 160, 220),
    "azores": (36, 40, 332, 340),
    "iceland": (63, 70, 335, 344),
    "urals": (45, 70, 40, 85),
    "arctic": (60, 90, 0, 360),
    "barents_kara": (66, 82, 15, 100),
}


def box_mean(field: xr.DataArray, box: str | None = None, where=None) -> xr.DataArray:
    """Area-weighted mean over a named box, or the globe, on a regular lat-lon grid."""
    weights = np.cos(np.deg2rad(field.lat)) * xr.ones_like(field.lon, dtype=float)
    if box:
        south, north, west, east = BOXES[box]
        lon = field.lon % 360
        weights = weights.where(
            (field.lat >= south) & (field.lat <= north) & (lon >= west) & (lon <= east), 0
        )
    if where is not None:
        weights = weights.where(where, 0)
    return field.weighted(weights).mean(("lat", "lon"))


def nao_index(hpa: xr.DataArray) -> xr.DataArray:
    return box_mean(hpa, "azores") - box_mean(hpa, "iceland")


def climate_indices(ts: xr.DataArray, land: xr.DataArray, psl=None) -> xr.Dataset:
    """Return monthly indices. `land` is the land fraction (0-1) on the grid of `ts`.

    The indices are raw area means: seasonal cycle and warming are still in them. Those that
    need pressure are left out when `psl` is missing.
    """
    ocean = xr.DataArray(
        land.values < 0.5, dims=("lat", "lon"), coords={"lat": ts.lat, "lon": ts.lon}
    )
    index = {
        "nino34": box_mean(ts, "nino34"),
        "amv": box_mean(ts, "amv", ocean),
        "gmst": box_mean(ts),
    }
    if psl is not None:
        hpa = psl / 100
        index["npi"] = box_mean(hpa, "north_pacific")
        index["nao"] = nao_index(hpa)
    return xr.Dataset(index)
