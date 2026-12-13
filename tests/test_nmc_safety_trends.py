from __future__ import annotations

import numpy as np
from rasterio.transform import from_origin

from src.nmc_safety_trends import (
    audit_accident_blackspots,
    compute_pixel_trend_ols,
    compute_spmdi_negligence_index,
)


def test_compute_pixel_trend_ols_exact_slope_and_significance() -> None:
    h, w = 16, 16
    valid = np.ones((h, w), dtype=bool)
    years = [2018, 2019, 2020, 2021, 2022]
    ntl_yearly = {}
    for yr in years:
        arr = np.full((h, w), 50.0, dtype=np.float32)
        # Top-left quadrant: exact +5.0 NTL/yr linear increase
        arr[:8, :8] = 20.0 + 5.0 * (yr - 2018)
        # Bottom-right quadrant: exact -4.0 NTL/yr linear decrease
        arr[8:, 8:] = 100.0 - 4.0 * (yr - 2018)
        ntl_yearly[yr] = arr

    res = compute_pixel_trend_ols(ntl_yearly, valid)
    assert np.allclose(res["slope"][:8, :8], 5.0, atol=1e-4)
    assert np.allclose(res["slope"][8:, 8:], -4.0, atol=1e-4)
    assert np.allclose(res["slope"][:8, 8:], 0.0, atol=1e-4)
    assert (res["trend_cls"][:8, :8] == 2).all()
    assert (res["trend_cls"][8:, 8:] == -2).all()
    assert (res["trend_cls"][:8, 8:] == 0).all()
    assert np.allclose(res["r_squared"][:8, :8], 1.0, atol=1e-4)


def test_spmdi_and_blackspot_audit_shapes_and_bounds() -> None:
    h, w = 64, 64
    tf = from_origin(298000.0, 2342000.0, 24.0, 24.0)
    crs = "EPSG:32644"
    valid = np.ones((h, w), dtype=bool)
    ndvi = np.full((h, w), 0.10, dtype=np.float32)
    mndwi = np.full((h, w), -0.15, dtype=np.float32)

    ntl_yearly = {}
    for yr in [2018, 2019, 2020, 2021, 2022]:
        arr = np.full((h, w), 60.0 - 3.0 * (yr - 2018), dtype=np.float32)
        arr[:20, :20] = 5.0  # chronic dark corner
        ntl_yearly[yr] = arr

    trend = compute_pixel_trend_ols(ntl_yearly, valid)
    spmdi_df, zmap = compute_spmdi_negligence_index(
        ntl_yearly, trend["slope"], ndvi, mndwi, valid, tf, crs, dark_thresh=10.0
    )
    assert len(spmdi_df) >= 1
    assert zmap.shape == (h, w)
    assert (spmdi_df["spmdi_negligence_index"] >= 0.0).all()
    assert (spmdi_df["spmdi_negligence_index"] <= 100.0).all()

    # Synthetic blackspot (in dark corner) vs control (in bright region)
    from pyproj import Transformer
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon_b, lat_b = to_wgs.transform(*(tf @ (10.0, 10.0)))
    lon_c, lat_c = to_wgs.transform(*(tf @ (48.0, 48.0)))

    bs_df, bs_stats, bs_geoms = audit_accident_blackspots(
        ntl_yearly,
        trend["slope"],
        ndvi,
        mndwi,
        valid,
        tf,
        crs,
        dark_thresh=10.0,
        blackspots=[{"name": "BS1", "corridor": "Test", "lat": lat_b, "lon": lon_b, "group": "Blackspot"}],
        controls=[{"name": "CT1", "corridor": "Test", "lat": lat_c, "lon": lon_c, "group": "Control"}],
        buffer_m=150.0,
    )
    assert len(bs_df) == 2 and len(bs_geoms) == 2
    assert bs_df.loc[bs_df["site_name"] == "BS1", "dark_pixel_pct"].iloc[0] == 100.0
    assert bs_df.loc[bs_df["site_name"] == "CT1", "dark_pixel_pct"].iloc[0] == 0.0
    assert bs_stats["n_blackspots"] == 1 and bs_stats["n_controls"] == 1
