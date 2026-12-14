from __future__ import annotations

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString

from src.stage2_liss4_fusion import (
    build_stage2_grid,
    disaggregate_24m_to_4_8m_flux_conserving,
    rasterize_roads_weighted_4_8m,
)


def test_build_stage2_grid_exact_subdivision() -> None:
    tf_24m = from_origin(300000.0, 2350000.0, 24.0, 24.0)
    tf_4_8m, shape_4_8m = build_stage2_grid(tf_24m, (10, 12), sub_factor=5)
    assert shape_4_8m == (50, 60)
    assert abs(tf_4_8m.a - 4.8) < 1e-6
    assert abs(tf_4_8m.e + 4.8) < 1e-6
    assert tf_4_8m.c == tf_24m.c
    assert tf_4_8m.f == tf_24m.f


def test_stage2_flux_conservation_and_road_preference() -> None:
    h_lr, w_lr = 4, 4
    sub = 5
    h_hr, w_hr = h_lr * sub, w_lr * sub

    ntl_24m = np.full((h_lr, w_lr), 100.0, dtype=np.float32)
    ndvi = np.full((h_hr, w_hr), 0.10, dtype=np.float32)
    ndvi[:, 15:] = 0.65  # vegetated park on right
    mndwi = np.full((h_hr, w_hr), -0.30, dtype=np.float32)
    mndwi[15:, :] = 0.35  # water body at bottom (inherited from LISS-3 SWIR)
    nir = np.full((h_hr, w_hr), 0.25, dtype=np.float32)
    valid = np.ones((h_hr, w_hr), dtype=bool)

    road_halo = np.zeros((h_hr, w_hr), dtype=np.float32)
    road_halo[4:7, :12] = 1.0  # road corridor
    road_mask = road_halo > 0.5

    # Canopy-occluded road segment (tree overhang NDVI=0.65 on road pixels)
    ndvi[4:7, 15:] = 0.65
    road_halo[4:7, 15:] = 1.0
    road_mask[4:7, 15:] = True

    out = disaggregate_24m_to_4_8m_flux_conserving(
        ntl_24m, ndvi, mndwi, nir, road_halo, valid, road_mask=road_mask, sub_factor=sub
    )
    hd = out["hd_ntl_4_8m"]
    assert out["block_flux_err_pct"] < 1e-3
    assert hd[4:7, :12].mean() > hd[0:3, :12].mean()
    assert hd[15:, :12].mean() < hd[4:7, :12].mean()
    # Canopy-occluded road must retain significantly more flux than adjacent non-road park
    assert hd[4:7, 15:].mean() > hd[10:13, 15:].mean()


def test_rasterize_roads_weighted_4_8m() -> None:
    tf_4_8m = from_origin(300000.0, 2350000.0, 4.8, 4.8)
    gdf = gpd.GeoDataFrame(
        {"highway": ["primary"], "geometry": [LineString([(300020.0, 2349950.0), (300100.0, 2349950.0)])]},
        crs="EPSG:32644",
    )
    mask, halo = rasterize_roads_weighted_4_8m(gdf, "EPSG:32644", tf_4_8m, (25, 25))
    assert mask.any()
    assert halo.max() == 1.0
    assert (halo > 0).sum() > mask.sum()
