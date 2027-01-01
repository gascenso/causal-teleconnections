"""Arctic sea-ice regions as latitude-longitude boxes: south, north, west, east (0 to 360)."""

import numpy as np

REGIONS = {
    "Barents-Kara": [(66, 82, 15, 100)],
    "Greenland-Nordic": [(58, 82, 318, 360), (58, 82, 0, 15)],
    "Baffin-Labrador": [(50, 66, 295, 318), (66, 80, 285, 318)],
    "Hudson Bay": [(50, 66, 264, 295), (66, 71, 270, 285)],
    "Bering": [(50, 66, 162, 204)],
    "Okhotsk": [(45, 62, 135, 162)],
    "Chukchi-Beaufort": [(66, 80, 180, 236)],
    "Laptev-East Siberian": [(66, 82, 100, 180)],
}
WHOLE_ARCTIC = "Whole Arctic"
NAMES = [*REGIONS, WHOLE_ARCTIC]


def region_masks(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Boolean masks (region, y, x) in the order of NAMES. Boxes do not overlap."""
    lon = lon % 360
    masks = [
        np.any([(lat >= s) & (lat < n) & (lon >= w) & (lon < e) for s, n, w, e in boxes], axis=0)
        for boxes in REGIONS.values()
    ]
    return np.stack([*masks, np.ones_like(masks[0])])
