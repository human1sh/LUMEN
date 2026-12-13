from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.transform import from_origin

from src.nmc_audit import (
    audit_lakes,
    compute_gini,
    compute_zone_benchmarks,
    export_darkspots_csv_gpkg,
    extract_darkspot_clusters,
    nearest_nmc_zone,
)


def _make_synthetic_nagpur_grid():
    """Create a synthetic 64x64 24 m UTM (EPSG:32644) grid centered near Nagpur."""
    h, w = 64, 64
    transform = from_origin(298000.0, 2342000.0, 24.0, 24.0)
    crs = "EPSG:32644"
    valid = np.ones((h, w), dtype=bool)

    # Default bright built-up city with realistic radiance spread (so bottom 25% is strictly < 40)
    rng = np.random.default_rng(42)
    ndvi = np.full((h, w), 0.10, dtype=np.float32)
    mndwi = np.full((h, w), -0.15, dtype=np.float32)
    hd_ntl_2022 = rng.uniform(50.0, 120.0, size=(h, w)).astype(np.float32)
    hd_ntl_2018 = rng.uniform(55.0, 125.0, size=(h, w)).astype(np.float32)

    # Water body (should be strictly excluded from dark-spots)
    mndwi[2:12, 2:12] = 0.45
    hd_ntl_2022[2:12, 2:12] = 2.0

    # Dense vegetation park (should be strictly excluded from dark-spots)
    ndvi[2:12, 50:60] = 0.65
    hd_ntl_2022[2:12, 50:60] = 3.0

    # Dark built-up Cluster A (larger: 6x6 = 36 px, declining from 2018 -> 2022)
    hd_ntl_2022[20:26, 15:21] = 4.0
    hd_ntl_2018[20:26, 15:21] = 10.0

    # Dark built-up Cluster B (smaller: 4x4 = 16 px, chronic legacy dark)
    hd_ntl_2022[40:44, 40:44] = 5.0
    hd_ntl_2018[40:44, 40:44] = 5.2

    return hd_ntl_2022, hd_ntl_2018, ndvi, mndwi, valid, transform, crs


def test_compute_gini_and_nearest_zone() -> None:
    assert np.isclose(compute_gini(np.array([10.0, 10.0, 10.0, 10.0])), 0.0, atol=1e-6)
    assert compute_gini(np.array([0.0, 0.0, 0.0, 100.0])) > 0.70
    assert compute_gini(np.array([])) == 0.0

    # Near Dharampeth
    assert "Dharampeth" in nearest_nmc_zone(21.1410, 79.0624)
    # Near Gandhibagh
    assert "Gandhibagh" in nearest_nmc_zone(21.1543, 79.1059)


def test_extract_darkspot_clusters_and_export(tmp_path: Path) -> None:
    hd_22, hd_18, ndvi, mndwi, valid, tf, crs = _make_synthetic_nagpur_grid()

    df, recs, label_map, stats = extract_darkspot_clusters(
        hd_22,
        ndvi,
        mndwi,
        valid,
        tf,
        crs,
        ndvi_builtup_max=0.20,
        mndwi_water_max=0.0,
        dark_percentile=1.5,
        min_pixels=5,
        top_k=10,
        ntl_yearly={2018: hd_18, 2022: hd_22},
    )

    # Exactly 2 built-up dark clusters (water & vegetation strictly excluded)
    assert len(df) == 2
    assert len(recs) == 2
    assert label_map[5, 5] == 0      # water excluded
    assert label_map[5, 55] == 0     # vegetation excluded
    assert label_map[22, 18] == 1    # larger Cluster A ranked #1
    assert label_map[42, 42] == 2    # smaller Cluster B ranked #2
    assert df.iloc[0]["pixel_count"] == 36
    assert df.iloc[1]["pixel_count"] == 16
    assert df.iloc[0]["priority_score"] > df.iloc[1]["priority_score"]
    assert df.iloc[0]["temporal_profile"] == "Dimmed / Declining Corridor"
    assert df.iloc[1]["temporal_profile"] == "Chronic Legacy Dark-Spot"
    assert stats["top_k_total_area_ha"] > 0

    csv_path = tmp_path / "darkspots.csv"
    gpkg_path = tmp_path / "darkspots.gpkg"
    export_darkspots_csv_gpkg(df, recs, crs, csv_path, gpkg_path)

    assert csv_path.exists() and gpkg_path.exists()
    df_read = pd.read_csv(csv_path)
    assert len(df_read) == 2
    assert {"rank", "centroid_lat", "centroid_lon", "priority_score"}.issubset(df_read.columns)

    poly_gdf = gpd.read_file(gpkg_path, layer="darkspot_polygons")
    pt_gdf = gpd.read_file(gpkg_path, layer="darkspot_centroids")
    assert len(poly_gdf) == 2 and len(pt_gdf) == 2
    assert str(poly_gdf.crs) == "EPSG:4326"
    assert str(pt_gdf.crs) == "EPSG:4326"


def test_zone_benchmarks_and_lake_audit() -> None:
    hd_22, hd_18, ndvi, mndwi, valid, tf, crs = _make_synthetic_nagpur_grid()
    bic = np.full_like(hd_22, 60.0)
    idx = np.full_like(hd_22, 20.0)

    zdf, zmap = compute_zone_benchmarks(
        hd_22, ndvi, mndwi, valid, tf, crs, dark_thresh=10.0, ntl_2018=hd_18
    )
    assert len(zdf) >= 1
    assert zmap.shape == hd_22.shape
    assert (zdf["uniformity_index"] >= 0.0).all() and (zdf["uniformity_index"] <= 1.0).all()

    # Lake centered on the synthetic water patch (rows 2..12, cols 2..12)
    from pyproj import Transformer
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    ux, uy = tf @ (7.0, 7.0)
    lon_l, lat_l = to_wgs.transform(ux, uy)
    ldf = audit_lakes(
        hd_22, bic, idx, mndwi, valid, tf, crs,
        lakes=[{"name": "Test Lake", "lat": lat_l, "lon": lon_l, "half_km": 0.4}],
    )
    assert len(ldf) == 1
    assert ldf.iloc[0]["water_pixels"] == 100
    assert ldf.iloc[0]["lumen_reduction_vs_bicubic_pct"] > 95.0
