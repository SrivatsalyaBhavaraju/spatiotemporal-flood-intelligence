"""
Task 2.4 -- compute the two OPTIONAL static node features (working.md SS1.3,
SS1.8) for every line-graph node (= road segment, task 2.2):

  - impervious_pct          -- % of a buffer around the segment classed
                               "built-up" (class 50) in ESA WorldCover 10m 2021.
  - ward_population_density -- Census 2011 persons/km2 of the study ward the
                               segment lies in, via a spatial join.

Written as a SEPARATE table keyed by `segment_id`, not as extra columns in
task 2.3's static_features.geojson: task 2.7's model input (X, F=6) and every
model/report built on it read that file, so adding columns there would be a
silent change to the frozen pipeline. Opting these features into a model is a
deliberate, separate decision (re-run 2.7 with them, retrain, re-evaluate).

impervious_pct method:
  Each segment is buffered by BUFFER_M meters in a metric CRS (never degrees),
  and the share of WorldCover pixels whose CENTER falls in the buffer that are
  class 50 is taken. A buffer, not the road line itself, because the road's
  own pixels are almost always "built-up" -- what matters for runoff is the
  surface draining TOWARD the road. 50m (~5 pixels either side) covers the
  adjacent plots/buildings without reaching the next street over in most of
  this dense grid. Water pixels count in the denominator: a segment beside the
  Adyar genuinely has less paved surface around it.
  Two known caveats, reported not hidden: WorldCover is 2021, six years after
  the Nov-Dec 2015 event (Chennai kept urbanizing, so this somewhat
  OVERstates 2015 imperviousness), and "built-up" is a land-cover class, not
  a measured imperviousness fraction -- a proxy, as working.md SS1.8 says.

ward_population_density method:
  No study ward exists in Census 2011 (the 2011 census used the old 155-ward
  corporation). Task 7.1 already solved that with a tested areal-weighting
  crosswalk -- reused here directly (single source of truth), so this value
  is IDENTICAL to 7.1's `population_density` indicator for the same ward.
  Segments are assigned to the ward containing their midpoint (as 7.1's own
  road-length check does); a segment whose midpoint falls in no ward (e.g. a
  road tracing an AOI edge) takes the nearest ward, flagged in
  `ward_assignment`.
  Resolution caveat: this is ONE value per ward -- 16 distinct values at most,
  fewer distinct underlying census units (see 7.1's report). Because the fused
  flood labels are also dominated by ward-level news fallback (RESULTS.md,
  task 5.4), a ward-constant feature lets a model memorize "ward -> label" on
  the training wards without learning anything that transfers to unseen
  wards. Use it with that in mind.

Usage:
    python src/graph/build_optional_static_features.py

Required inputs:
    data/processed/graph/line_graph_nodes.geojson  -- task 2.2
    data/raw/landcover/worldcover_2021.tif          -- src/ground_truth/fetch_worldcover.py
    data/raw/wards/study_wards.geojson              -- task 1.3
    data/raw/census/*                               -- src/optimizer/fetch_census.py (task 7.1)

Outputs (data/processed/graph/):
    optional_static_features.csv                    -- one row per segment_id
    optional_static_features_validation_report.json -- see validate_optional_static_features()

Handoff: join onto static_features.geojson / the line graph by `segment_id`.
"""
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.optimizer.build_vulnerability_index import (  # noqa: E402
    TOWN_UNIT_WARDS,
    allocate_counts,
    compute_crosswalk_weights,
)

PROCESSED_GRAPH_DIR = REPO_ROOT / "data" / "processed" / "graph"
LINE_GRAPH_NODES = PROCESSED_GRAPH_DIR / "line_graph_nodes.geojson"
LANDCOVER_PATH = REPO_ROOT / "data" / "raw" / "landcover" / "worldcover_2021.tif"
STUDY_WARDS_PATH = REPO_ROOT / "data" / "raw" / "wards" / "study_wards.geojson"
CENSUS_DIR = REPO_ROOT / "data" / "raw" / "census"
OLD_WARDS_PATH = CENSUS_DIR / "chennai_wards_2008.geojson"
PCA_PATH = CENSUS_DIR / "pca_wards_2011.csv"
OUT_CSV = PROCESSED_GRAPH_DIR / "optional_static_features.csv"
REPORT_PATH = PROCESSED_GRAPH_DIR / "optional_static_features_validation_report.json"

METRIC_CRS = "EPSG:32644"  # UTM 44N, same metric CRS as task 7.1 (and 2.3's auto-detected UTM)
BUFFER_M = 50.0
BUILT_UP_CLASS = 50


class OptionalFeatureError(FileNotFoundError):
    """Raised when a required input is missing. Names the exact path and the
    script that produces it (same convention as Phase2FeatureError)."""


def _require_file(path: Path, produced_by: str) -> Path:
    if not path.exists():
        raise OptionalFeatureError(
            f"Required artifact not found: {path}\n"
            f"This file is produced by {produced_by}. Run it first."
        )
    return path


# --------------------------------------------------------------------------
# impervious_pct
# --------------------------------------------------------------------------

def compute_impervious_pct(
    segments: gpd.GeoDataFrame,
    landcover_path: Path = LANDCOVER_PATH,
    buffer_m: float = BUFFER_M,
    built_up_class: int = BUILT_UP_CLASS,
) -> tuple[np.ndarray, np.ndarray]:
    """Percent of valid land-cover pixels (center inside the segment's
    `buffer_m` buffer) that are `built_up_class`.

    Returns (impervious_pct, n_valid_pixels), both len(segments). A buffer
    with no valid pixels (outside the raster / all nodata) gives NaN and 0.
    """
    with rasterio.open(landcover_path) as src:
        data = src.read(1)
        nodata = src.nodata
        transform = src.transform
        raster_crs = src.crs

    buffers = segments.geometry.to_crs(METRIC_CRS).buffer(buffer_m).to_crs(raster_crs)
    height, width = data.shape
    pct = np.full(len(segments), np.nan)
    n_valid = np.zeros(len(segments), dtype=int)

    for i, geom in enumerate(buffers):
        minx, miny, maxx, maxy = geom.bounds
        row_start, col_start = rowcol(transform, minx, maxy, op=math.floor)
        row_stop, col_stop = rowcol(transform, maxx, miny, op=math.ceil)
        row_start, col_start = max(row_start, 0), max(col_start, 0)
        row_stop, col_stop = min(row_stop + 1, height), min(col_stop + 1, width)
        if row_stop <= row_start or col_stop <= col_start:
            continue

        window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
        sub = data[row_start:row_stop, col_start:col_stop]
        inside = geometry_mask(
            [geom], out_shape=sub.shape, transform=window_transform(window, transform), invert=True
        )
        valid = inside if nodata is None else inside & (sub != nodata)
        n = int(valid.sum())
        if n:
            pct[i] = 100.0 * float(np.count_nonzero(sub[valid] == built_up_class)) / n
            n_valid[i] = n

    return pct, n_valid


# --------------------------------------------------------------------------
# ward_population_density
# --------------------------------------------------------------------------

def compute_ward_population_density(
    study_wards: gpd.GeoDataFrame,
    old_wards: gpd.GeoDataFrame,
    pca: pd.DataFrame,
    town_unit_wards: dict = TOWN_UNIT_WARDS,
) -> pd.Series:
    """Census 2011 persons/km2 per study ward (index = Ward_No), via task
    7.1's areal-weighting crosswalk. Both GeoDataFrames must be in METRIC_CRS
    with `Ward_No` / `old_ward_no` columns."""
    weights = compute_crosswalk_weights(study_wards, old_wards, town_unit_wards=town_unit_wards)
    population = allocate_counts(weights, pca)["TOT_P"]
    area_km2 = study_wards.set_index("Ward_No").area / 1e6
    return (population / area_km2.reindex(population.index)).rename("ward_population_density")


def assign_segments_to_wards(segments: gpd.GeoDataFrame, study_wards: gpd.GeoDataFrame) -> pd.DataFrame:
    """Ward of each segment's midpoint; nearest ward if the midpoint is in none.

    Returns DataFrame indexed like `segments` with columns
    [ward_no, ward_assignment] where ward_assignment is "within" or "nearest".
    """
    mid = gpd.GeoDataFrame(
        {"segment_id": segments["segment_id"].values},
        geometry=segments.geometry.to_crs(METRIC_CRS).interpolate(0.5, normalized=True).values,
        crs=METRIC_CRS,
    )
    wards = study_wards[["Ward_No", "geometry"]].to_crs(METRIC_CRS)

    within = gpd.sjoin(mid, wards, predicate="within", how="left")
    within = within[~within.index.duplicated(keep="first")]  # a point on a shared boundary can hit 2 wards
    ward_no = within["Ward_No"]
    assignment = pd.Series(np.where(ward_no.notna(), "within", "nearest"), index=mid.index)

    missing = ward_no.isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(mid[missing], wards, how="left")
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        ward_no = ward_no.copy()
        ward_no.loc[missing] = nearest["Ward_No"]

    return pd.DataFrame(
        {"ward_no": ward_no.astype(int).values, "ward_assignment": assignment.values}, index=segments.index
    )


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_optional_static_features(
    line_graph_nodes_path: Path = LINE_GRAPH_NODES,
    landcover_path: Path = LANDCOVER_PATH,
    study_wards_path: Path = STUDY_WARDS_PATH,
    old_wards_path: Path = OLD_WARDS_PATH,
    pca_path: Path = PCA_PATH,
) -> pd.DataFrame:
    _require_file(line_graph_nodes_path, "src/graph/build_line_graph.py (task 2.2)")
    _require_file(landcover_path, "src/ground_truth/fetch_worldcover.py (task 2.4)")
    _require_file(study_wards_path, "src/graph/fetch_osm.py (task 1.3)")
    _require_file(old_wards_path, "src/optimizer/fetch_census.py (task 7.1)")
    _require_file(pca_path, "src/optimizer/fetch_census.py (task 7.1)")

    segments = gpd.read_file(line_graph_nodes_path)
    if "segment_id" not in segments.columns or segments.crs is None:
        raise OptionalFeatureError(f"{line_graph_nodes_path} lacks `segment_id` or a CRS -- re-run task 2.2.")

    study_wards = gpd.read_file(study_wards_path).to_crs(METRIC_CRS)
    study_wards["Ward_No"] = study_wards["Ward_No"].astype(int)
    old_wards = gpd.read_file(old_wards_path).to_crs(METRIC_CRS)
    old_wards["old_ward_no"] = old_wards["ward"].astype(int)
    pca = pd.read_csv(pca_path)

    impervious, n_pixels = compute_impervious_pct(segments, landcover_path)
    density = compute_ward_population_density(study_wards, old_wards, pca)
    wards = assign_segments_to_wards(segments, study_wards)

    return pd.DataFrame(
        {
            "segment_id": segments["segment_id"].values,
            "impervious_pct": impervious,
            "n_landcover_pixels": n_pixels,
            "ward_no": wards["ward_no"].values,
            "ward_assignment": wards["ward_assignment"].values,
            "ward_population_density": wards["ward_no"].map(density).values,
        }
    )


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def _describe(series: pd.Series, unit: str) -> dict:
    valid = series.dropna()
    return {
        "missing_count": int(series.isna().sum()),
        "min": float(valid.min()) if len(valid) else None,
        "max": float(valid.max()) if len(valid) else None,
        "mean": round(float(valid.mean()), 3) if len(valid) else None,
        "median": round(float(valid.median()), 3) if len(valid) else None,
        "unit": unit,
    }


def validate_optional_static_features(features: pd.DataFrame) -> dict:
    n = len(features)
    report = {
        "task": "2.4",
        "counts": {"segments": n, "unique_segment_ids": int(features["segment_id"].nunique())},
        "impervious_pct": {
            **_describe(features["impervious_pct"], "% of buffer built-up"),
            "buffer_m": BUFFER_M,
            "mean_pixels_per_buffer": round(float(features["n_landcover_pixels"].mean()), 1),
            "segments_with_zero_valid_pixels": int((features["n_landcover_pixels"] == 0).sum()),
        },
        "ward_population_density": {
            **_describe(features["ward_population_density"], "persons/km2 (Census 2011)"),
            "distinct_values": int(features["ward_population_density"].nunique()),
            "segments_per_ward": {int(k): int(v) for k, v in features["ward_no"].value_counts().sort_index().items()},
            "assigned_by_nearest_ward": int((features["ward_assignment"] == "nearest").sum()),
        },
        "spearman_impervious_vs_density": round(
            float(features["impervious_pct"].rank().corr(features["ward_population_density"].rank())), 3
        ),
    }
    return report


def main():
    print(f"Loading task 2.2 line-graph nodes <- {LINE_GRAPH_NODES}")
    try:
        features = build_optional_static_features()
    except OptionalFeatureError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        raise SystemExit(1)

    PROCESSED_GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUT_CSV, index=False)
    print(f"  -> {len(features)} segments -> {OUT_CSV}")

    report = validate_optional_static_features(features)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  validation report -> {REPORT_PATH}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
