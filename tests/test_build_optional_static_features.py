"""
Unit tests for src/graph/build_optional_static_features.py (task 2.4).

Uses a tiny synthetic land-cover GeoTIFF and synthetic wards/census rows so
the buffer-zonal-stat, ward-assignment and density logic can be checked
against hand-computable answers. The real outputs (17,195 segments, density
identical to task 7.1's indicator for all 16 wards) are validated by running
`python src/graph/build_optional_static_features.py` -- see developing.md's
task 2.4 notes.

Run with:
    pytest tests/test_build_optional_static_features.py -v
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.graph.build_optional_static_features import (  # noqa: E402
    METRIC_CRS,
    OptionalFeatureError,
    assign_segments_to_wards,
    build_optional_static_features,
    compute_impervious_pct,
    compute_ward_population_density,
)
from src.optimizer.build_vulnerability_index import COUNT_COLUMNS  # noqa: E402

# Synthetic land cover: 40x40 px of 0.0001 deg (~11m) over lon [80.200, 80.204],
# lat [12.996, 13.000]. West half (cols 0-19) built-up (50), east half tree (10),
# and the bottom 5 rows nodata (0).
WEST, NORTH, PX, N = 80.200, 13.000, 0.0001, 40
MID_LON = WEST + PX * N / 2  # 80.202, the built-up/tree boundary


def _write_landcover(tmp_path):
    data = np.full((N, N), 10, dtype="uint8")
    data[:, : N // 2] = 50
    data[-5:, :] = 0
    path = tmp_path / "worldcover_2021.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=N, width=N, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(WEST, NORTH, PX, PX), nodata=0,
    ) as dst:
        dst.write(data, 1)
    return path


def _segments(**geoms):
    return gpd.GeoDataFrame(
        {"segment_id": list(geoms)}, geometry=list(geoms.values()), crs="EPSG:4326"
    )


def test_impervious_pct_matches_landcover_halves(tmp_path):
    lc = _write_landcover(tmp_path)
    segs = _segments(
        built=LineString([(80.2005, 12.9990), (80.2010, 12.9990)]),  # deep in the west half
        tree=LineString([(80.2030, 12.9990), (80.2035, 12.9990)]),  # deep in the east half
        straddle=LineString([(MID_LON, 12.9985), (MID_LON, 12.9995)]),  # north-south on the boundary
        outside=LineString([(80.5, 13.5), (80.501, 13.5)]),  # off the raster
    )
    pct, n = compute_impervious_pct(segs, lc, buffer_m=20)

    assert pct[0] == pytest.approx(100.0)
    assert pct[1] == pytest.approx(0.0)
    assert 35.0 < pct[2] < 65.0  # symmetric buffer over the boundary -> about half
    assert np.isnan(pct[3]) and n[3] == 0
    assert (n[:3] > 0).all()


def test_impervious_pct_ignores_nodata_pixels(tmp_path):
    lc = _write_landcover(tmp_path)
    # Bottom edge of the raster: part of the buffer is nodata, the rest built-up.
    bottom_lat = NORTH - PX * (N - 5)  # top of the nodata band
    segs = _segments(edge=LineString([(80.2005, bottom_lat), (80.2010, bottom_lat)]))
    pct, n = compute_impervious_pct(segs, lc, buffer_m=20)
    full_pct, full_n = compute_impervious_pct(
        _segments(inner=LineString([(80.2005, 12.9990), (80.2010, 12.9990)])), lc, buffer_m=20
    )
    assert pct[0] == pytest.approx(100.0)  # nodata excluded from the denominator, not counted as 0
    assert 0 < n[0] < full_n[0]


def _wards():
    # Two 1km x 1km wards side by side, in the metric CRS.
    x0, y0 = 412_000, 1_436_000
    return gpd.GeoDataFrame(
        {"Ward_No": [1, 2]},
        geometry=[box(x0, y0, x0 + 1000, y0 + 1000), box(x0 + 1000, y0, x0 + 2000, y0 + 1000)],
        crs=METRIC_CRS,
    ), (x0, y0)


def test_assign_segments_within_and_nearest():
    wards, (x0, y0) = _wards()
    segs = gpd.GeoDataFrame(
        {"segment_id": ["a", "b", "c"]},
        geometry=[
            LineString([(x0 + 100, y0 + 500), (x0 + 300, y0 + 500)]),  # inside ward 1
            LineString([(x0 + 1500, y0 + 200), (x0 + 1500, y0 + 400)]),  # inside ward 2
            LineString([(x0 + 1800, y0 + 1100), (x0 + 1900, y0 + 1100)]),  # 100m north of ward 2
        ],
        crs=METRIC_CRS,
    ).to_crs("EPSG:4326")

    out = assign_segments_to_wards(segs, wards)
    assert out["ward_no"].tolist() == [1, 2, 2]
    assert out["ward_assignment"].tolist() == ["within", "within", "nearest"]


def _pca(pops):
    rows = []
    for unit_id, tot_p in pops.items():
        row = {c: 0 for c in COUNT_COLUMNS}
        row.update(unit_id=unit_id, TOT_P=tot_p)
        rows.append(row)
    return pd.DataFrame(rows)


def test_ward_population_density_from_crosswalk():
    wards, (x0, y0) = _wards()
    # One old ward covering BOTH new wards exactly (2 km2, 20,000 people):
    # areal weighting splits it 50/50 -> 10,000 / 1 km2 each.
    old = gpd.GeoDataFrame({"old_ward_no": [7]}, geometry=[box(x0, y0, x0 + 2000, y0 + 1000)], crs=METRIC_CRS)
    density = compute_ward_population_density(wards, old, _pca({"chennai_old_ward_7": 20_000}), town_unit_wards={})
    assert density.loc[1] == pytest.approx(10_000)
    assert density.loc[2] == pytest.approx(10_000)


def test_build_names_missing_input(tmp_path):
    with pytest.raises(OptionalFeatureError, match="build_line_graph.py"):
        build_optional_static_features(line_graph_nodes_path=tmp_path / "missing.geojson")
