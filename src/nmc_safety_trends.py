from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine
from scipy import stats
from shapely.geometry import Point

from src.nmc_audit import NMC_ZONES, compute_gini, nearest_nmc_zone

# Verified Nagpur Traffic Police Official Accident Blackspots (within Nagpur LISS-3 AOI)
# Coordinates geocoded via OpenStreetMap Nominatim (bounded to Nagpur municipal limits).
# Official Nagpur Traffic Police definition: 500 m stretch with recurring fatal/serious crashes.
NAGPUR_OFFICIAL_BLACKSPOTS: List[Dict[str, Any]] = [
    {"name": "Bhandewadi / Pardi Corridor", "corridor": "Pardi (Bhandara Rd)", "lat": 21.14127, "lon": 79.15932, "group": "Blackspot"},
    {"name": "Kalamna Market Square", "corridor": "Pardi / Kamptee", "lat": 21.16785, "lon": 79.14091, "group": "Blackspot"},
    {"name": "Indora Chowk", "corridor": "Kamptee Rd / Indora", "lat": 21.17369, "lon": 79.10073, "group": "Blackspot"},
    {"name": "Automotive Square", "corridor": "Kamptee Rd", "lat": 21.18579, "lon": 79.11951, "group": "Blackspot"},
    {"name": "Mankapur Square", "corridor": "Koradi Rd", "lat": 21.18781, "lon": 79.07909, "group": "Blackspot"},
    {"name": "Khapri Naka (MIHAN)", "corridor": "Wardha Rd", "lat": 21.04935, "lon": 79.04784, "group": "Blackspot"},
    {"name": "Hingna T-Point", "corridor": "Hingna Rd", "lat": 21.12306, "lon": 79.03780, "group": "Blackspot"},
    {"name": "MIDC Hingna / IC Square", "corridor": "Hingna MIDC", "lat": 21.12687, "lon": 79.00639, "group": "Blackspot"},
    {"name": "Wadi / 8th Mile", "corridor": "Amravati Rd", "lat": 21.14914, "lon": 78.97771, "group": "Blackspot"},
    {"name": "Dighori Naka", "corridor": "Umred Rd", "lat": 21.11862, "lon": 79.12529, "group": "Blackspot"},
]

# Matched Nagpur Central Arterial Control Intersections (non-blackspot major squares)
NAGPUR_CONTROL_INTERSECTIONS: List[Dict[str, Any]] = [
    {"name": "Variety Square (Sitabuldi)", "corridor": "Central Core", "lat": 21.14350, "lon": 79.08099, "group": "Control"},
    {"name": "Shankar Nagar Square", "corridor": "West Nagpur", "lat": 21.13621, "lon": 79.06164, "group": "Control"},
    {"name": "Law College Square", "corridor": "Amravati Rd Core", "lat": 21.14682, "lon": 79.06189, "group": "Control"},
    {"name": "Ajni Square", "corridor": "Wardha Rd Core", "lat": 21.11821, "lon": 79.07211, "group": "Control"},
    {"name": "Medical Square", "corridor": "Central-South", "lat": 21.13145, "lon": 79.09772, "group": "Control"},
    {"name": "RBI Square (Civil Lines)", "corridor": "Civil Lines", "lat": 21.15264, "lon": 79.08097, "group": "Control"},
    {"name": "LIC Square", "corridor": "Kamptee Rd Core", "lat": 21.15562, "lon": 79.08176, "group": "Control"},
    {"name": "Deekshabhoomi Square", "corridor": "South-West Core", "lat": 21.12820, "lon": 79.06693, "group": "Control"},
    {"name": "Bajaj Nagar Square", "corridor": "West Nagpur", "lat": 21.12759, "lon": 79.06159, "group": "Control"},
]


def compute_pixel_trend_ols(
    ntl_yearly: Dict[int, np.ndarray],
    valid: np.ndarray,
    *,
    p_alpha: float = 0.10,
    slope_deadband: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Compute exact pixel-wise Ordinary Least Squares (OLS) linear trend across all available years:
        y_t = alpha + beta * t + eps_t

    Equations (vectorized over H x W pixels):
        t_c   = t - mean(t)
        beta  = sum(t_c * (y_t - mean(y))) / sum(t_c^2)
        y_hat = mean(y) + beta * t_c
        s_e^2 = sum((y_t - y_hat)^2) / (n - 2)
        se_b  = sqrt(s_e^2 / sum(t_c^2))
        t_val = beta / se_b
        p_val = 2 * (1 - CDF_t(|t_val|, df = n - 2))

    Returns dict with:
        - slope:      beta (NTL radiance units / year)
        - p_value:    two-sided Student-t p-value
        - r_squared:  coefficient of determination R^2 in [0, 1]
        - trend_cls:  int8 class map:
                        +2 = Statistically Increasing (beta > 0, p < p_alpha)
                        +1 = Moderately Increasing    (beta > +slope_deadband)
                         0 = Stable                   (|beta| <= slope_deadband)
                        -1 = Moderately Decreasing    (beta < -slope_deadband)
                        -2 = Statistically Decreasing (beta < 0, p < p_alpha)
    """
    years = sorted(ntl_yearly.keys())
    n = len(years)
    if n < 3:
        raise ValueError(f"Need at least 3 years for OLS trend significance; got {years}.")

    stack = np.stack([ntl_yearly[y].astype(np.float64) for y in years], axis=0)  # (T, H, W)
    t = np.array(years, dtype=np.float64)
    t_c = t - t.mean()
    sxx = float(np.sum(t_c ** 2))

    y_mean = stack.mean(axis=0)
    y_c = stack - y_mean[None, :, :]
    sxy = np.sum(t_c[:, None, None] * y_c, axis=0)
    slope = sxy / sxx

    y_hat = y_mean[None, :, :] + slope[None, :, :] * t_c[:, None, None]
    ss_res = np.sum((stack - y_hat) ** 2, axis=0)
    ss_tot = np.sum(y_c ** 2, axis=0)
    r_squared = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)
    r_squared = np.clip(r_squared, 0.0, 1.0)

    dof = n - 2
    se_beta = np.sqrt(np.maximum(ss_res / dof, 0.0) / sxx)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(
            se_beta > 1e-12,
            slope / se_beta,
            np.where(np.abs(slope) > 1e-12, np.sign(slope) * 1e6, 0.0),
        )
    p_value = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)

    trend_cls = np.zeros(valid.shape, dtype=np.int8)
    trend_cls[valid & (slope > slope_deadband)] = 1
    trend_cls[valid & (slope < -slope_deadband)] = -1
    trend_cls[valid & (slope > 0.0) & (p_value < p_alpha)] = 2
    trend_cls[valid & (slope < 0.0) & (p_value < p_alpha)] = -2

    return {
        "slope": np.where(valid, slope, 0.0).astype(np.float32),
        "p_value": np.where(valid, p_value, 1.0).astype(np.float32),
        "r_squared": np.where(valid, r_squared, 0.0).astype(np.float32),
        "trend_cls": trend_cls,
    }


def compute_spmdi_negligence_index(
    ntl_yearly: Dict[int, np.ndarray],
    slope_map: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    crs: Any,
    dark_thresh: float,
    *,
    zones: Optional[List[Dict[str, Any]]] = None,
    ndvi_builtup_max: float = 0.25,
    decline_slope_thresh: float = -1.0,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Compute the Streetlight Provisioning & Maintenance Deficit Index (SPMDI, 0-100)
    for each NMC Administrative Zone (higher = greater lighting neglect / deficit).

    Four auditable, dimensionless components (weights sum to 1.0):
      1. Chronic Dark Share (30%):   % of built-up pixels <= dark_thresh in >= 80% of years
      2. Sustained Decline (25%):    % of built-up pixels with OLS slope < -1.0 NTL/yr
      3. Intra-Zone Gini (20%):      Gini inequality of latest 24 m HD-NTL within built-up pixels
      4. Median Deficit Depth (25%): max(0, 1 - zone_median / city_builtup_median)
    """
    zlist = zones or NMC_ZONES
    years = sorted(ntl_yearly.keys())
    latest_yr = years[-1]
    hd_latest = ntl_yearly[latest_yr]
    h, w = hd_latest.shape

    # Voronoi assignment to NMC Zone centroids (4x downsampled for speed, exact enough at 24 m)
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    step = 4
    rows = np.arange(0, h, step) + 0.5 * step
    cols = np.arange(0, w, step) + 0.5 * step
    cc, rr = np.meshgrid(cols, rows)
    xx = transform.c + cc * transform.a
    yy = transform.f + rr * transform.e
    z_xy = [to_utm.transform(z["lon"], z["lat"]) for z in zlist]
    dists = np.stack([(xx - zx) ** 2 + (yy - zy) ** 2 for zx, zy in z_xy], axis=0)
    zone_map = np.repeat(np.repeat(np.argmin(dists, axis=0), step, axis=0), step, axis=1)[:h, :w]

    built_all = valid & (ndvi < ndvi_builtup_max) & (mndwi < 0.0)
    city_built_median = float(np.median(hd_latest[built_all])) if built_all.any() else 1.0

    # Pixel-wise fraction of years spent in the dark regime (<= dark_thresh)
    dark_yr_count = np.zeros((h, w), dtype=np.int32)
    for yr in years:
        dark_yr_count += (ntl_yearly[yr] <= dark_thresh).astype(np.int32)
    chronic_dark_mask = built_all & (dark_yr_count >= int(np.ceil(0.8 * len(years))))

    px_km2 = (float(abs(transform.a)) ** 2) / 1e6
    rows_out: List[Dict[str, Any]] = []

    for idx, z in enumerate(zlist):
        zb = (zone_map == idx) & built_all
        if not zb.any():
            continue
        bvals = hd_latest[zb]
        bslopes = slope_map[zb]

        chronic_dark_pct = float(100.0 * chronic_dark_mask[zb].mean())
        declining_pct = float(100.0 * (bslopes < decline_slope_thresh).mean())
        increasing_pct = float(100.0 * (bslopes > abs(decline_slope_thresh)).mean())
        gini_val = compute_gini(bvals)
        zone_median = float(np.median(bvals))
        deficit_depth_ratio = float(np.clip(1.0 - zone_median / max(city_built_median, 1e-6), 0.0, 1.0))

        # Component sub-scores (each scaled to 0-100 before weighting)
        c_chronic = min(100.0, chronic_dark_pct * 2.0)  # 50% chronic dark -> 100
        c_decline = min(100.0, declining_pct)
        c_gini = gini_val * 100.0
        c_depth = deficit_depth_ratio * 100.0

        spmdi = 0.30 * c_chronic + 0.25 * c_decline + 0.20 * c_gini + 0.25 * c_depth
        if spmdi >= 65.0:
            tier = "Critical Deficit"
        elif spmdi >= 50.0:
            tier = "High Deficit"
        elif spmdi >= 35.0:
            tier = "Moderate Deficit"
        else:
            tier = "Low Deficit"

        rows_out.append(
            {
                "zone_no": z["zone_no"],
                "zone_name": z["zone_name"],
                "builtup_km2": round(float(zb.sum() * px_km2), 2),
                "median_hd_ntl": round(zone_median, 2),
                "mean_slope_ntl_yr": round(float(bslopes.mean()), 2),
                "increasing_builtup_pct": round(increasing_pct, 1),
                "declining_builtup_pct": round(declining_pct, 1),
                "chronic_dark_pct": round(chronic_dark_pct, 1),
                "intra_zone_gini": round(gini_val, 3),
                "median_deficit_pct": round(deficit_depth_ratio * 100.0, 1),
                "comp_chronic_30": round(0.30 * c_chronic, 1),
                "comp_decline_25": round(0.25 * c_decline, 1),
                "comp_gini_20": round(0.20 * c_gini, 1),
                "comp_depth_25": round(0.25 * c_depth, 1),
                "spmdi_negligence_index": round(spmdi, 1),
                "deficit_tier": tier,
            }
        )

    df = pd.DataFrame(rows_out).sort_values("spmdi_negligence_index", ascending=False).reset_index(drop=True)
    df.insert(0, "neglect_rank", np.arange(1, len(df) + 1))
    return df, zone_map


def audit_accident_blackspots(
    ntl_yearly: Dict[int, np.ndarray],
    slope_map: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    crs: Any,
    dark_thresh: float,
    *,
    blackspots: Optional[List[Dict[str, Any]]] = None,
    controls: Optional[List[Dict[str, Any]]] = None,
    buffer_m: float = 500.0,
    ndvi_builtup_max: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluate 24 m HD-NTL illumination and 2018-latest trend slope inside a 500 m radius
    (official Nagpur Traffic Police blackspot definition) around designated accident
    blackspots vs. matched central arterial control intersections.
    """
    years = sorted(ntl_yearly.keys())
    first_yr, latest_yr = years[0], years[-1]
    hd_first = ntl_yearly[first_yr]
    hd_latest = ntl_yearly[latest_yr]

    sites = (blackspots or NAGPUR_OFFICIAL_BLACKSPOTS) + (controls or NAGPUR_CONTROL_INTERSECTIONS)
    h, w = hd_latest.shape
    px_m = float(abs(transform.a))
    rad_px = max(2, int(round(buffer_m / px_m)))
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    built_all = valid & (ndvi < ndvi_builtup_max) & (mndwi < 0.0)
    rows: List[Dict[str, Any]] = []
    geoms: List[Dict[str, Any]] = []

    for site in sites:
        ux, uy = to_utm.transform(site["lon"], site["lat"])
        col_c = int(round((ux - transform.c) / transform.a))
        row_c = int(round((uy - transform.f) / transform.e))
        if not (0 <= row_c < h and 0 <= col_c < w):
            continue

        r0, r1 = max(0, row_c - rad_px), min(h, row_c + rad_px + 1)
        c0, c1 = max(0, col_c - rad_px), min(w, col_c + rad_px + 1)
        yy, xx = np.ogrid[r0:r1, c0:c1]
        circ = ((yy - row_c) ** 2 + (xx - col_c) ** 2) <= (rad_px ** 2)

        v_sub = valid[r0:r1, c0:c1] & circ
        b_sub = built_all[r0:r1, c0:c1] & circ
        eval_mask = b_sub if b_sub.sum() >= 5 else v_sub
        if not eval_mask.any():
            continue

        ntl_22 = hd_latest[r0:r1, c0:c1][eval_mask]
        ntl_18 = hd_first[r0:r1, c0:c1][eval_mask]
        slp = slope_map[r0:r1, c0:c1][eval_mask]

        mean_22 = float(ntl_22.mean())
        med_22 = float(np.median(ntl_22))
        mean_18 = float(ntl_18.mean())
        dark_pct = float(100.0 * (ntl_22 <= dark_thresh).mean())
        mean_slope = float(slp.mean())
        pct_chg = 100.0 * (mean_22 - mean_18) / max(mean_18, 1e-3)

        if mean_slope >= 2.0:
            remed_status = "Brightening (High-Mast / Growth)"
        elif mean_slope <= -2.0:
            remed_status = "Darkening (Dimmed / Unremediated)"
        else:
            remed_status = "Stable"

        rec = {
            "site_name": site["name"],
            "corridor": site["corridor"],
            "group": site["group"],
            "nearest_nmc_zone": nearest_nmc_zone(site["lat"], site["lon"]),
            "lat": round(float(site["lat"]), 5),
            "lon": round(float(site["lon"]), 5),
            "eval_pixels": int(eval_mask.sum()),
            f"mean_hd_ntl_{first_yr}": round(mean_18, 2),
            f"mean_hd_ntl_{latest_yr}": round(mean_22, 2),
            f"median_hd_ntl_{latest_yr}": round(med_22, 2),
            "dark_pixel_pct": round(dark_pct, 1),
            "mean_slope_ntl_yr": round(mean_slope, 2),
            f"pct_change_{first_yr}_{latest_yr}": round(pct_chg, 1),
            "lighting_status": remed_status,
        }
        rows.append(rec)
        geoms.append({"rec": rec, "point_utm": Point(ux, uy), "buf_utm": Point(ux, uy).buffer(buffer_m)})

    df = pd.DataFrame(rows)
    bs = df[df["group"] == "Blackspot"]
    ct = df[df["group"] == "Control"]

    stat_summary: Dict[str, Any] = {
        "n_blackspots": int(len(bs)),
        "n_controls": int(len(ct)),
        "buffer_m": float(buffer_m),
        "years": [first_yr, latest_yr],
    }
    if len(bs) >= 2 and len(ct) >= 2:
        med_col = f"median_hd_ntl_{latest_yr}"
        u_ntl, p_ntl = stats.mannwhitneyu(bs[med_col], ct[med_col], alternative="two-sided")
        u_dk, p_dk = stats.mannwhitneyu(bs["dark_pixel_pct"], ct["dark_pixel_pct"], alternative="two-sided")
        u_slp, p_slp = stats.mannwhitneyu(bs["mean_slope_ntl_yr"], ct["mean_slope_ntl_yr"], alternative="two-sided")

        # Point-biserial / Spearman correlation between Blackspot indicator (1 vs 0) and darkness/NTL
        is_bs = (df["group"] == "Blackspot").astype(int).values
        rho_dark, p_rho_dark = stats.spearmanr(is_bs, df["dark_pixel_pct"].values)
        rho_med, p_rho_med = stats.spearmanr(is_bs, df[med_col].values)

        stat_summary.update(
            {
                "blackspot_mean_of_medians_ntl": round(float(bs[med_col].mean()), 2),
                "control_mean_of_medians_ntl": round(float(ct[med_col].mean()), 2),
                "blackspot_mean_dark_pct": round(float(bs["dark_pixel_pct"].mean()), 1),
                "control_mean_dark_pct": round(float(ct["dark_pixel_pct"].mean()), 1),
                "blackspot_mean_slope_yr": round(float(bs["mean_slope_ntl_yr"].mean()), 2),
                "control_mean_slope_yr": round(float(ct["mean_slope_ntl_yr"].mean()), 2),
                "mwu_median_ntl_p": round(float(p_ntl), 4),
                "mwu_dark_pct_p": round(float(p_dk), 4),
                "mwu_slope_p": round(float(p_slp), 4),
                "spearman_blackspot_vs_dark_rho": round(float(rho_dark), 3),
                "spearman_blackspot_vs_dark_p": round(float(p_rho_dark), 4),
                "spearman_blackspot_vs_median_ntl_rho": round(float(rho_med), 3),
                "spearman_blackspot_vs_median_ntl_p": round(float(p_rho_med), 4),
            }
        )

    return df, stat_summary, geoms


def run_nmc_safety_trends(cfg: Dict[str, Any], slug: str = "nagpur") -> Dict[str, Any]:
    """
    Run Points 1, 2, and 3 for Nagpur:
      1. Multi-year (2018-present) OLS increasing/decreasing streetlight presence map
      2. Per-zone Streetlight Provisioning & Maintenance Deficit Index (SPMDI)
      3. Accident Blackspot x Streetlight Illumination correlation & remediation audit
    """
    city_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = city_dir / "geotiffs"
    fig_dir = city_dir / "figures"
    rep_dir = city_dir / "reports"

    # Auto-discover all available annual 24 m HD-NTL rasters (2018..2026)
    ntl_yearly: Dict[int, np.ndarray] = {}
    hd_2022_path = geo_dir / f"{slug}_hd_ntl_24m.tif"
    if not hd_2022_path.exists():
        raise FileNotFoundError(f"Missing {hd_2022_path}. Run `python main.py city` and `python main.py nmc_audit` first.")

    with rasterio.open(hd_2022_path) as s:
        arr22 = s.read(1).astype(np.float32)
        crs = s.crs
        transform = s.transform
        h, w = s.height, s.width
        valid = arr22 > -9000.0
        ntl_yearly[2022] = np.where(valid, np.maximum(arr22, 0.0), 0.0)

    for yr in range(2018, 2027):
        p = geo_dir / f"{slug}_hd_ntl_24m_{yr}.tif"
        if p.exists():
            with rasterio.open(p) as s:
                a = s.read(1).astype(np.float32)
                ntl_yearly[yr] = np.where(valid & (a > -9000.0), np.maximum(a, 0.0), 0.0)

    with rasterio.open(geo_dir / f"{slug}_ndvi_24m.tif") as s:
        ndvi = s.read(1).astype(np.float32)
        valid &= ndvi > -9000.0
    with rasterio.open(geo_dir / f"{slug}_mndwi_24m.tif") as s:
        mndwi = s.read(1).astype(np.float32)
        valid &= mndwi > -9000.0

    years = sorted(ntl_yearly.keys())
    print(f"Running multi-year OLS trend, SPMDI negligence index & blackspot correlation over years {years}...")

    # 1. Pixel-wise OLS Trend & Significance Map
    trend = compute_pixel_trend_ols(ntl_yearly, valid)
    hr_profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "nodata": -9999.0,
    }
    slope_tif = geo_dir / f"{slug}_ntl_trend_slope_24m.tif"
    with rasterio.open(slope_tif, "w", **hr_profile) as dst:
        dst.write(np.where(valid, trend["slope"], -9999.0).astype(np.float32), 1)

    cls_profile = dict(hr_profile, dtype="int8", nodata=-128)
    cls_tif = geo_dir / f"{slug}_ntl_trend_class_24m.tif"
    with rasterio.open(cls_tif, "w", **cls_profile) as dst:
        dst.write(np.where(valid, trend["trend_cls"], -128).astype(np.int8), 1)

    # Dark threshold from built-up bottom 25% (consistent with SNO. 53)
    built_strict = valid & (ndvi < 0.25) & (mndwi < 0.0)
    dark_thresh = float(np.percentile(ntl_yearly[years[-1]][built_strict], 25.0))

    # 2. SPMDI Negligence / Deficit Index per NMC Zone
    spmdi_df, zone_map = compute_spmdi_negligence_index(
        ntl_yearly, trend["slope"], ndvi, mndwi, valid, transform, crs, dark_thresh
    )
    spmdi_csv = rep_dir / f"{slug}_spmdi_negligence_index.csv"
    spmdi_df.to_csv(spmdi_csv, index=False)

    # 3. Accident Blackspot x Streetlight Correlation Audit
    bs_df, bs_stats, bs_geoms = audit_accident_blackspots(
        ntl_yearly, trend["slope"], ndvi, mndwi, valid, transform, crs, dark_thresh
    )
    bs_csv = rep_dir / f"{slug}_blackspot_lighting_audit.csv"
    bs_df.to_csv(bs_csv, index=False)

    # Export QGIS GeoPackage for Blackspots & Controls (500 m buffers + points)
    bs_gpkg = geo_dir / f"{slug}_blackspots_audit.gpkg"
    if bs_gpkg.exists():
        bs_gpkg.unlink()
    if bs_geoms:
        buf_gdf = gpd.GeoDataFrame([g["rec"] for g in bs_geoms], geometry=[g["buf_utm"] for g in bs_geoms], crs=crs).to_crs("EPSG:4326")
        pt_gdf = gpd.GeoDataFrame([g["rec"] for g in bs_geoms], geometry=[g["point_utm"] for g in bs_geoms], crs=crs).to_crs("EPSG:4326")
        buf_gdf.to_file(bs_gpkg, layer="blackspot_buffers_500m", driver="GPKG")
        pt_gdf.to_file(bs_gpkg, layer="blackspot_points", driver="GPKG")

    # 4. Generate 3 Publication-Grade Figures
    fig_trend = _plot_trend_map(
        trend["slope"], trend["trend_cls"], built_strict, valid, spmdi_df, years, fig_dir / f"{slug}_streetlight_trend_map.png"
    )
    fig_spmdi = _plot_spmdi_chart(
        spmdi_df, zone_map, valid, built_strict, fig_dir / f"{slug}_spmdi_ward_negligence.png"
    )
    fig_corr = _plot_blackspot_correlation(
        bs_df, bs_stats, spmdi_df, years, fig_dir / f"{slug}_accident_lighting_correlation.png"
    )

    summary = {
        "years_analyzed": years,
        "builtup_dark_threshold_p25": round(dark_thresh, 2),
        "citywide_builtup_trend_summary": {
            "pct_stat_increasing": round(float(100.0 * (trend["trend_cls"][built_strict] == 2).mean()), 1),
            "pct_mod_increasing": round(float(100.0 * (trend["trend_cls"][built_strict] == 1).mean()), 1),
            "pct_stable": round(float(100.0 * (trend["trend_cls"][built_strict] == 0).mean()), 1),
            "pct_mod_decreasing": round(float(100.0 * (trend["trend_cls"][built_strict] == -1).mean()), 1),
            "pct_stat_decreasing": round(float(100.0 * (trend["trend_cls"][built_strict] == -2).mean()), 1),
        },
        "spmdi_top3_neglect": spmdi_df.head(3)[["zone_name", "spmdi_negligence_index", "deficit_tier"]].to_dict(orient="records"),
        "blackspot_safety_stats": bs_stats,
        "outputs": {
            "slope_tif": str(slope_tif),
            "trend_class_tif": str(cls_tif),
            "spmdi_csv": str(spmdi_csv),
            "blackspot_csv": str(bs_csv),
            "blackspot_gpkg": str(bs_gpkg),
            "trend_figure": str(fig_trend),
            "spmdi_figure": str(fig_spmdi),
            "correlation_figure": str(fig_corr),
        },
    }
    out_json = rep_dir / f"{slug}_safety_trends_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== LUMEN x NMC TREND, SPMDI & ROAD-SAFETY AUDIT COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary


def _plot_trend_map(
    slope: np.ndarray,
    trend_cls: np.ndarray,
    built_mask: np.ndarray,
    valid: np.ndarray,
    spmdi_df: pd.DataFrame,
    years: List[int],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=180)
    yr_lbl = f"{years[0]}–{years[-1]}"

    # Panel A: Continuous OLS Slope (NTL/yr)
    s_vis = np.where(valid, slope, 0.0)
    slim = max(float(np.percentile(np.abs(slope[built_mask]), 97)), 15.0)
    im = axes[0].imshow(s_vis, cmap="RdBu_r", vmin=-slim, vmax=slim)
    cb = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label("OLS Slope β (NTL / yr)", fontsize=8.5)
    axes[0].set_title(f"A. Pixel-Wise Lighting Trend Slope ({yr_lbl})\nRed = Brightening | Blue = Dimming / Loss", fontsize=10, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Panel B: 5-Class Significance Map on Built-Up Footprint with clear legend
    rgb = np.full((*slope.shape, 3), 0.12, dtype=np.float32)
    rgb[valid & (~built_mask)] = [0.16, 0.18, 0.22]
    rgb[built_mask & (trend_cls == 0)] = [0.78, 0.78, 0.78]
    rgb[built_mask & (trend_cls == -1)] = [0.42, 0.70, 0.90]
    rgb[built_mask & (trend_cls == -2)] = [0.05, 0.28, 0.68]
    rgb[built_mask & (trend_cls == 1)] = [0.98, 0.65, 0.28]
    rgb[built_mask & (trend_cls == 2)] = [0.85, 0.12, 0.12]
    axes[1].imshow(rgb)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=(0.85, 0.12, 0.12), label="Sig. Rise (p<0.10)"),
        Patch(facecolor=(0.98, 0.65, 0.28), label="Mod. Rise"),
        Patch(facecolor=(0.78, 0.78, 0.78), label="Stable"),
        Patch(facecolor=(0.42, 0.70, 0.90), label="Mod. Drop"),
        Patch(facecolor=(0.05, 0.28, 0.68), label="Sig. Drop (p<0.10)"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower left", fontsize=7.2, framealpha=0.88, ncol=2)
    axes[1].set_title(f"B. Significant Streetlight Presence Trend ({yr_lbl})\nBuilt-Up Pixels Only (NDVI<0.25, MNDWI<0)", fontsize=10, fontweight="bold")
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    # Panel C: Per-Zone % Increasing vs % Decreasing Built-Up Streetlight Presence
    z = spmdi_df.sort_values("declining_builtup_pct", ascending=True)
    y_pos = np.arange(len(z))
    axes[2].barh(y_pos, -z["declining_builtup_pct"], color="#2471a3", alpha=0.9, label="Decreasing (β < -1/yr)")
    axes[2].barh(y_pos, z["increasing_builtup_pct"], color="#d35400", alpha=0.9, label="Increasing (β > +1/yr)")
    axes[2].axvline(0, color="black", lw=1.0)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(z["zone_name"], fontsize=8.8)
    axes[2].set_xlabel("% of Zone Built-Up Area (← Declining | Increasing →)", fontsize=9)
    axes[2].set_title(f"C. Zone-Wise Increasing vs. Decreasing Share\n({yr_lbl} Built-Up Pixels, NDVI<0.25)", fontsize=10, fontweight="bold")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_spmdi_chart(
    spmdi_df: pd.DataFrame,
    zone_map: np.ndarray,
    valid: np.ndarray,
    built_mask: np.ndarray,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Stacked Component Breakdown of SPMDI (0-100)
    z = spmdi_df.sort_values("spmdi_negligence_index", ascending=True)
    y_pos = np.arange(len(z))
    b1 = z["comp_chronic_30"].values
    b2 = z["comp_decline_25"].values
    b3 = z["comp_gini_20"].values
    b4 = z["comp_depth_25"].values

    axes[0].barh(y_pos, b1, color="#922b21", label="Chronic Dark Share (30%)")
    axes[0].barh(y_pos, b2, left=b1, color="#2e86c1", label="Sustained Decline Share (25%)")
    axes[0].barh(y_pos, b3, left=b1 + b2, color="#f39c12", label="Intra-Zone Gini Inequality (20%)")
    axes[0].barh(y_pos, b4, left=b1 + b2 + b3, color="#7d3c98", label="Median Deficit Depth (25%)")
    for idx_i, (_, row) in enumerate(z.iterrows()):
        axes[0].text(
            row["spmdi_negligence_index"] + 1.0,
            idx_i,
            f"{row['spmdi_negligence_index']:.1f} ({row['deficit_tier']})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"Z{int(r.zone_no)}: {r.zone_name}" for r in z.itertuples()], fontsize=9)
    axes[0].set_xlim(0, 108)
    axes[0].set_xlabel("SPMDI Negligence / Deficit Score (0–100, Higher = Greater Neglect)", fontsize=9.5)
    axes[0].set_title("A. NMC Zone Streetlight Provisioning & Maintenance Deficit Index (SPMDI)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel B: Spatial Map of Nagpur Shaded by Zone SPMDI
    score_by_idx = {}
    for idx_z, zmeta in enumerate(NMC_ZONES):
        match = spmdi_df[spmdi_df["zone_no"] == zmeta["zone_no"]]
        score_by_idx[idx_z] = float(match.iloc[0]["spmdi_negligence_index"]) if len(match) else np.nan
    spmdi_grid = np.vectorize(lambda k: score_by_idx.get(int(k), np.nan))(zone_map)
    spmdi_grid = np.where(valid, spmdi_grid, np.nan)

    im = axes[1].imshow(spmdi_grid, cmap="YlOrRd", vmin=20.0, vmax=80.0)
    # Darken built-up contour subtly for geographic reference
    axes[1].contour(built_mask.astype(float), levels=[0.5], colors=["black"], linewidths=0.25, alpha=0.35)
    cb = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cb.set_label("SPMDI Score (Higher = Worse)", fontsize=8.5)
    axes[1].set_title("B. Spatial Distribution of Lighting Deficit (Voronoi Zone Proxy)\nBlack Outline = 24 m Built-Up Footprint", fontsize=10, fontweight="bold")
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_blackspot_correlation(
    bs_df: pd.DataFrame,
    bs_stats: Dict[str, Any],
    spmdi_df: pd.DataFrame,
    years: List[int],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=180)
    latest_yr = years[-1]
    med_col = f"median_hd_ntl_{latest_yr}"

    bs = bs_df[bs_df["group"] == "Blackspot"]
    ct = bs_df[bs_df["group"] == "Control"]

    # Panel A: Blackspots vs Control Intersections — Dark-Built-Up Fraction (%)
    data_a = [ct["dark_pixel_pct"].values, bs["dark_pixel_pct"].values]
    bp = axes[0].boxplot(data_a, tick_labels=["Central Arterial\nControls (n={})".format(len(ct)), "Traffic Police\nBlackspots (n={})".format(len(bs))],
                         patch_artist=True, widths=0.45)
    bp["boxes"][0].set_facecolor("#27ae60")
    bp["boxes"][1].set_facecolor("#c0392b")
    for b in bp["boxes"]:
        b.set_alpha(0.55)
    for i, vals in enumerate(data_a, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        axes[0].scatter(np.full(len(vals), i) + jitter, vals, color="black", s=34, zorder=4, alpha=0.8)
    p_dk = bs_stats.get("mwu_dark_pct_p", float("nan"))
    rho_dk = bs_stats.get("spearman_blackspot_vs_dark_rho", float("nan"))
    axes[0].set_ylabel("Under-Lit Built-Up Fraction within 500 m (%)", fontsize=9)
    axes[0].set_title(f"A. Streetlight Absence: Blackspots vs. Controls\nMann-Whitney p={p_dk:.4f} | Spearman ρ={rho_dk:+.2f}", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Remediation Quadrant — Current Median HD-NTL vs Multi-Year Slope (beta)
    axes[1].scatter(ct[med_col], ct["mean_slope_ntl_yr"], c="#27ae60", s=75, marker="s", edgecolors="black", label="Control Intersections", zorder=3)
    axes[1].scatter(bs[med_col], bs["mean_slope_ntl_yr"], c="#c0392b", s=95, marker="o", edgecolors="black", label="Official Blackspots", zorder=4)
    axes[1].axhline(0, color="black", ls="--", lw=1.0, alpha=0.7)
    axes[1].axvline(float(bs_df[med_col].median()), color="#7f8c8d", ls=":", lw=1.0)
    # Staggered label offsets so no blackspot names overlap in Panel B
    offset_cycle = [(6, 5), (6, -11), (-58, 6), (6, 4), (-62, -10)]
    for k_idx, (_, r) in enumerate(bs.sort_values(med_col).iterrows()):
        short = r["site_name"].split("(")[0].split("/")[0].strip()[:18]
        dx_pt, dy_pt = offset_cycle[k_idx % len(offset_cycle)]
        axes[1].annotate(
            short,
            (r[med_col], r["mean_slope_ntl_yr"]),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.3,
            color="#78281f",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.72, lw=0),
        )
    axes[1].set_xlabel(f"500 m Buffer Median 24 m HD-NTL ({latest_yr})", fontsize=9)
    axes[1].set_ylabel(f"Lighting Trend Slope β ({years[0]}–{latest_yr}, NTL/yr)", fontsize=9)
    axes[1].set_title("B. Blackspot Illumination & Remediation Trajectory\nUpper-Right = Remediated | Lower-Left = Dark & Worsening", fontsize=9.8, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")

    # Panel C: Median HD-NTL Comparison + Nagpur Blackspot Persistence Context
    data_c = [ct[med_col].values, bs[med_col].values]
    bp2 = axes[2].boxplot(data_c, tick_labels=["Controls", "Blackspots"], patch_artist=True, widths=0.45)
    bp2["boxes"][0].set_facecolor("#2980b9")
    bp2["boxes"][1].set_facecolor("#e67e22")
    for b in bp2["boxes"]:
        b.set_alpha(0.60)
    for i, vals in enumerate(data_c, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        axes[2].scatter(np.full(len(vals), i) + jitter, vals, color="black", s=34, zorder=4, alpha=0.8)
    p_med = bs_stats.get("mwu_median_ntl_p", float("nan"))
    rho_med = bs_stats.get("spearman_blackspot_vs_median_ntl_rho", float("nan"))
    axes[2].set_ylabel(f"500 m Buffer Median 24 m HD-NTL ({latest_yr})", fontsize=9)
    axes[2].set_title(f"C. Radiance Deficit at Designated Blackspots\nMann-Whitney p={p_med:.4f} | Spearman ρ={rho_med:+.2f}", fontsize=10, fontweight="bold")
    axes[2].text(
        0.04, 0.94,
        "Nagpur Traffic Police Context:\n• 23 designated blackspots static (2021–24)\n• 51+ fatalities at core blackspots\n• Fatalities fell 345 (2024) → 270 (2025)\n  after high-mast & enforcement drives",
        transform=axes[2].transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef9e7", ec="#d4ac0d", alpha=0.92),
    )
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("LUMEN × NMC 2026: Road-Safety & Streetlight Absence Correlation Audit (Nagpur)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
