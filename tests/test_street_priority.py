from __future__ import annotations

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString

from src.street_priority import compute_graph_criticality, score_street_segments


def test_graph_criticality_ranks_arterials_above_dead_ends() -> None:
    # Build a small road cross with a central arterial spine and a side dead-end spur
    lines = [
        LineString([(300000, 2350000), (300200, 2350000)]),  # central arterial 1
        LineString([(300200, 2350000), (300400, 2350000)]),  # central arterial 2
        LineString([(300200, 2349800), (300200, 2350000)]),  # cross street S
        LineString([(300200, 2350000), (300200, 2350200)]),  # cross street N
        LineString([(300400, 2350000), (300450, 2350050)]),  # residential stub
    ]
    gdf = gpd.GeoDataFrame(
        {"highway": ["primary", "primary", "secondary", "secondary", "residential"], "geometry": lines},
        crs="EPSG:32644",
    )
    crit = compute_graph_criticality(gdf, blackspots=[], k_pivots=10)
    assert crit.shape == (5,)
    assert np.all((crit >= 0.0) & (crit <= 1.0))
    assert crit[0] > crit[4]


def test_score_street_segments_prioritizes_dark_critical_roads() -> None:
    tf = from_origin(300000.0, 2350500.0, 4.8, 4.8)
    ntl = np.full((120, 120), 300.0, dtype=np.float32)
    ntl[80:115, :] = 10.0  # southern dark zone

    ndvi = np.full((120, 120), 0.10, dtype=np.float32)
    ndvi[80:115, :] = 0.60  # tree canopy over southern road

    lines = [
        LineString([(300050, 2350400), (300450, 2350400)]),  # bright northern primary
        LineString([(300050, 2350050), (300450, 2350050)]),  # dark + canopy-occluded primary
    ]
    gdf_utm = gpd.GeoDataFrame(
        {"osm_id": [1, 2], "name": ["Lit Ave", "Dark Ave"], "highway": ["primary", "primary"], "geometry": lines},
        crs="EPSG:32644",
    )
    scored = score_street_segments(
        gdf_utm.to_crs("EPSG:4326"),
        ntl,
        tf,
        "EPSG:32644",
        ndvi_arr=ndvi,
        ndvi_transform=tf,
        dark_thresh=100.0,
    )
    assert len(scored) == 2
    assert scored.loc[1, "priority_score"] > scored.loc[0, "priority_score"]
    assert scored.loc[1, "canopy_occluded_frac"] > 0.5
    assert scored.loc[1, "est_solar_poles"] > 0
