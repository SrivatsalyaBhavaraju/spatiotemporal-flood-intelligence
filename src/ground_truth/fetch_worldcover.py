"""
Task 2.4 (input) -- fetch ESA WorldCover 10m (2021, v200) land cover for the
study wards. Task 2.4 derives each road segment's `impervious_pct` from its
"built-up" class (working.md SS1.8: "Derived from WorldCover 'built-up'
class", buffer + zonal stats).

WorldCover is published as Cloud-Optimized GeoTIFFs on a public S3 bucket
(CC-BY-4.0, no login), in 3x3 degree tiles named by their lower-left corner.
The whole study AOI (~lon 80.19-80.28, lat 12.96-13.03) sits inside tile
N12E078 (lat 12-15, lon 78-81). Rather than download the full ~100MB+ tile,
this reads ONLY the AOI window over HTTP (GDAL /vsicurl/ range requests) and
writes a small clipped raster -- the same "clip to AOI + buffer, commit the
small result" approach task 1.5's fetch_dem.py uses for SRTM.

Usage:
    python src/ground_truth/fetch_worldcover.py

Output (data/raw/landcover/, committed -- small, see .gitignore):
    worldcover_2021.tif -- uint8 class codes, EPSG:4326, ~10m, AOI + buffer.
                           Class 50 = built-up; 0 = nodata. Full legend:
                           https://esa-worldcover.org/en/data-access
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform

REPO_ROOT = Path(__file__).resolve().parents[2]
WARDS = REPO_ROOT / "data" / "raw" / "wards" / "study_wards.geojson"
OUT_DIR = REPO_ROOT / "data" / "raw" / "landcover"
OUT_PATH = OUT_DIR / "worldcover_2021.tif"

WORLDCOVER_TILE = "N12E078"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    f"ESA_WorldCover_10m_2021_v200_{WORLDCOVER_TILE}_Map.tif"
)
# Same margin as fetch_dem.py, so segments at the AOI edge (and the buffer
# task 2.4 draws around them) still land on real pixels.
AOI_BUFFER_DEG = 0.01
BUILT_UP_CLASS = 50


def fetch_worldcover(wards_path: Path = WARDS, out_path: Path = OUT_PATH, url: str = WORLDCOVER_URL) -> Path:
    wards = gpd.read_file(wards_path).to_crs("EPSG:4326")
    minx, miny, maxx, maxy = wards.total_bounds
    bounds = (minx - AOI_BUFFER_DEG, miny - AOI_BUFFER_DEG, maxx + AOI_BUFFER_DEG, maxy + AOI_BUFFER_DEG)

    print(f"Reading AOI window {np.round(bounds, 4).tolist()} from {url} ...")
    with rasterio.open(f"/vsicurl/{url}") as src:
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=window)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            transform=window_transform(window, src.transform),
            compress="lzw",
            tiled=False,
        )
        for key in ("blockxsize", "blockysize", "interleave"):
            profile.pop(key, None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)

    print(f"  saved -> {out_path} ({out_path.stat().st_size / 1e3:.0f} KB, {data.shape[1]}x{data.shape[0]} px)")
    print(f"  built-up (class {BUILT_UP_CLASS}) share of window: {100 * np.mean(data == BUILT_UP_CLASS):.1f}%")
    return out_path


if __name__ == "__main__":
    fetch_worldcover()
