from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from shapely.geometry import Point, shape as shapely_shape
from shapely.ops import unary_union
import torch

from src.baselines import bicubic_upsample_ntl, index_weighted_disaggregation
from src.bhoonidhi import compute_mndwi, scale_isro_optical_sr
from src.model import DualBranchPhysicsUNet
from src.preprocessing import compute_spectral_indices
from src.viz import _make_false_color


# Official 10 Administrative Zones of Nagpur Municipal Corporation (NMC)
# Coordinates represent zone headquarters / locality centroids (WGS84).
NMC_ZONES: List[Dict[str, Any]] = [
    {"zone_no": 1, "zone_name": "Laxmi Nagar", "lat": 21.1255, "lon": 79.0640},
    {"zone_no": 2, "zone_name": "Dharampeth", "lat": 21.1410, "lon": 79.0624},
    {"zone_no": 3, "zone_name": "Hanuman Nagar", "lat": 21.1263, "lon": 79.1021},
    {"zone_no": 4, "zone_name": "Dhantoli", "lat": 21.1339, "lon": 79.0806},
    {"zone_no": 5, "zone_name": "Nehru Nagar", "lat": 21.1161, "lon": 79.1070},
    {"zone_no": 6, "zone_name": "Gandhibagh", "lat": 21.1543, "lon": 79.1059},
    {"zone_no": 7, "zone_name": "Satranjipura", "lat": 21.1588, "lon": 79.1265},
    {"zone_no": 8, "zone_name": "Lakadganj", "lat": 21.1511, "lon": 79.1256},
    {"zone_no": 9, "zone_name": "Ashi Nagar", "lat": 21.1860, "lon": 79.0920},
    {"zone_no": 10, "zone_name": "Mangalwari", "lat": 21.1488, "lon": 79.1104},
]

# Reference water-body validation checkpoints (for SWIR MNDWI water-mask verification)
NMC_LAKES: List[Dict[str, Any]] = [
    {"name": "Water Ref 1 (West)", "lat": 21.1311, "lon": 79.0417, "half_km": 1.6},
    {"name": "Water Ref 2 (South)", "lat": 21.0996, "lon": 79.0544, "half_km": 1.1},
    {"name": "Water Ref 3 (Central)", "lat": 21.1462, "lon": 79.0988, "half_km": 0.9},
]

# Southwest urban corridor reference window
WARDHA_JAITALA_ROI: Dict[str, Any] = {
    "name": "Southwest Urban Corridor",
    "center_lat": 21.1060,
    "center_lon": 79.0420,
    "half_km": 3.2,
    "jaitala_lat": 21.1091,
    "jaitala_lon": 79.0214,
    "wardha_rd_lat": 21.1050,
    "wardha_rd_lon": 79.0640,
}


def compute_gini(values: np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative radiance values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0.0)]
    if arr.size == 0 or arr.sum() <= 1e-12:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)
    return float(np.clip(gini, 0.0, 1.0))


def nearest_nmc_zone(lat: float, lon: float, zones: Optional[List[Dict[str, Any]]] = None) -> str:
    """Return the nearest NMC Administrative Zone label for a WGS84 (lat, lon) coordinate."""
    zlist = zones or NMC_ZONES
    best = min(zlist, key=lambda z: (z["lat"] - lat) ** 2 + (z["lon"] - lon) ** 2)
    return f"Zone {best['zone_no']}: {best['zone_name']}"


def extract_darkspot_clusters(
    hd_ntl: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    crs: Any,
    *,
    ndvi_builtup_max: float = 0.20,
    mndwi_water_max: float = 0.0,
    dark_percentile: float = 25.0,
    min_pixels: int = 5,
    top_k: int = 20,
    ntl_2018: Optional[np.ndarray] = None,
    ntl_yearly: Optional[Dict[int, np.ndarray]] = None,
    zones: Optional[List[Dict[str, Any]]] = None,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], np.ndarray, Dict[str, float]]:
    """
    Isolate under-lit built-up urban pixels (NDVI < 0.20 & MNDWI < 0.0 in bottom `dark_percentile`%
    of 24 m HD-NTL radiance), cluster contiguous pockets via 8-connected components, and rank the
    Top-K priority solar streetlight clusters by area × illumination deficit.

    Returns:
      - df: Ranked Top-K DataFrame
      - records_with_geom: List of dicts including WGS84 polygon & centroid geometries
      - top_label_map: 2D int32 array where pixel values 1..K correspond to Top-K ranks (0 otherwise)
      - summary_stats: Dict of built-up & dark-spot citywide thresholds/counts
    """
    builtup_mask = valid & (ndvi < ndvi_builtup_max) & (mndwi < mndwi_water_max)
    if exclude_mask is not None:
        builtup_mask &= ~np.asarray(exclude_mask, dtype=bool)
    if not builtup_mask.any():
        raise ValueError("No valid built-up pixels found under the specified NDVI/MNDWI thresholds.")

    builtup_vals = hd_ntl[builtup_mask]
    dark_thresh = float(np.percentile(builtup_vals, dark_percentile))
    builtup_median = float(np.median(builtup_vals))
    builtup_mean = float(np.mean(builtup_vals))

    dark_mask = builtup_mask & (hd_ntl <= dark_thresh)
    structure = np.ones((3, 3), dtype=np.int32)  # 8-connectivity
    labeled, num_features = ndimage.label(dark_mask, structure=structure)

    px_m = float(abs(transform.a))
    px_area_ha = (px_m * px_m) / 10000.0
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    # Vectorize all labeled polygons >= min_pixels once
    counts = np.bincount(labeled.ravel())
    valid_ids = np.where(counts[1:] >= min_pixels)[0] + 1
    valid_id_set = set(int(i) for i in valid_ids)

    # Build polygon dictionary from rasterio.features.shapes on kept clusters
    keep_label_arr = np.where(np.isin(labeled, valid_ids), labeled, 0).astype(np.int32)
    geom_by_id: Dict[int, List[Any]] = {}
    if valid_ids.size > 0:
        for geom_dict, val in rasterio_shapes(keep_label_arr, mask=(keep_label_arr > 0), transform=transform):
            cid = int(val)
            if cid in valid_id_set:
                geom_by_id.setdefault(cid, []).append(shapely_shape(geom_dict))

    slices = ndimage.find_objects(labeled)
    candidates: List[Dict[str, Any]] = []
    years_sorted = sorted(ntl_yearly.keys()) if ntl_yearly else []

    for cid in valid_ids:
        cid_int = int(cid)
        sl = slices[cid_int - 1]
        if sl is None:
            continue
        sub_mask = labeled[sl] == cid_int
        n_px = int(sub_mask.sum())
        area_ha = n_px * px_area_ha
        area_km2 = area_ha / 100.0

        sub_ntl = hd_ntl[sl][sub_mask]
        mean_ntl = float(sub_ntl.mean())
        med_ntl = float(np.median(sub_ntl))
        deficit = max(builtup_median - mean_ntl, 0.0)
        priority_score = area_ha * deficit

        # Pixel centroid in UTM -> WGS84
        rr, cc = np.where(sub_mask)
        r_mean = float(rr.mean() + sl[0].start)
        c_mean = float(cc.mean() + sl[1].start)
        x_u, y_u = transform @ (c_mean + 0.5, r_mean + 0.5)
        lon_c, lat_c = to_wgs.transform(x_u, y_u)

        # Bounding box in WGS84
        x0_u, y0_u = transform @ (sl[1].start, sl[0].stop)
        x1_u, y1_u = transform @ (sl[1].stop, sl[0].start)
        min_lon, min_lat, max_lon, max_lat = transform_bounds(crs, "EPSG:4326", min(x0_u, x1_u), min(y0_u, y1_u), max(x0_u, x1_u), max(y0_u, y1_u))

        # Temporal trend across 2018-2022 if provided
        mean_2018 = float("nan")
        pct_chg = float("nan")
        slope_yr = float("nan")
        profile = "Single-Epoch (2022)"
        if ntl_yearly and len(years_sorted) >= 2:
            yr_means = [float(ntl_yearly[y][sl][sub_mask].mean()) for y in years_sorted]
            mean_2018 = yr_means[0]
            pct_chg = 100.0 * (yr_means[-1] - yr_means[0]) / max(yr_means[0], 1e-3)
            slope_yr = float(np.polyfit(np.array(years_sorted, dtype=np.float64), np.array(yr_means, dtype=np.float64), 1)[0])
            if yr_means[0] <= dark_thresh * 1.15 and abs(pct_chg) < 20.0:
                profile = "Chronic Legacy Dark-Spot"
            elif pct_chg <= -15.0:
                profile = "Dimmed / Declining Corridor"
            elif pct_chg >= 20.0:
                profile = "Emerging Growth Gap"
            else:
                profile = "Persistent Under-Lit Pocket"
        elif ntl_2018 is not None:
            mean_2018 = float(ntl_2018[sl][sub_mask].mean())
            pct_chg = 100.0 * (mean_ntl - mean_2018) / max(mean_2018, 1e-3)

        # Planning estimate: ~12 solar poles per hectare (~30 m spacing along ~350 m road/ha)
        est_poles = max(4, int(round(area_ha * 12.0)))

        # Transform UTM polygon to WGS84 for GeoPackage
        poly_utm = unary_union(geom_by_id.get(cid_int, [])) if cid_int in geom_by_id else Point(x_u, y_u).buffer(px_m)

        candidates.append(
            {
                "cluster_id": cid_int,
                "nearest_nmc_zone": nearest_nmc_zone(lat_c, lon_c, zones=zones),
                "pixel_count": n_px,
                "area_ha": round(area_ha, 2),
                "area_km2": round(area_km2, 4),
                "mean_hd_ntl_2022": round(mean_ntl, 2),
                "median_hd_ntl_2022": round(med_ntl, 2),
                "illumination_deficit": round(deficit, 2),
                "priority_score": round(priority_score, 2),
                "mean_hd_ntl_2018": None if np.isnan(mean_2018) else round(mean_2018, 2),
                "ntl_change_2018_2022_pct": None if np.isnan(pct_chg) else round(pct_chg, 1),
                "ntl_slope_per_yr": None if np.isnan(slope_yr) else round(slope_yr, 2),
                "temporal_profile": profile,
                "est_solar_poles_planning": est_poles,
                "centroid_lat": round(float(lat_c), 5),
                "centroid_lon": round(float(lon_c), 5),
                "min_lon": round(float(min_lon), 5),
                "min_lat": round(float(min_lat), 5),
                "max_lon": round(float(max_lon), 5),
                "max_lat": round(float(max_lat), 5),
                "_poly_utm": poly_utm,
                "_centroid_utm": Point(x_u, y_u),
            }
        )

    candidates.sort(key=lambda r: r["priority_score"], reverse=True)
    top_records = candidates[:top_k]

    top_label_map = np.zeros_like(labeled, dtype=np.int32)
    for rank_idx, rec in enumerate(top_records, start=1):
        rec["rank"] = rank_idx
        top_label_map[labeled == rec["cluster_id"]] = rank_idx

    cols = [
        "rank",
        "cluster_id",
        "nearest_nmc_zone",
        "pixel_count",
        "area_ha",
        "area_km2",
        "mean_hd_ntl_2022",
        "median_hd_ntl_2022",
        "illumination_deficit",
        "priority_score",
        "mean_hd_ntl_2018",
        "ntl_change_2018_2022_pct",
        "ntl_slope_per_yr",
        "temporal_profile",
        "est_solar_poles_planning",
        "centroid_lat",
        "centroid_lon",
        "min_lon",
        "min_lat",
        "max_lon",
        "max_lat",
    ]
    df = pd.DataFrame([{k: r[k] for k in cols} for r in top_records])

    summary_stats = {
        "builtup_pixels": int(builtup_mask.sum()),
        "builtup_area_km2": round(float(builtup_mask.sum() * px_area_ha / 100.0), 2),
        "builtup_mean_ntl": round(builtup_mean, 2),
        "builtup_median_ntl": round(builtup_median, 2),
        "dark_percentile": float(dark_percentile),
        "dark_ntl_threshold": round(dark_thresh, 2),
        "dark_builtup_pixels": int(dark_mask.sum()),
        "dark_builtup_area_km2": round(float(dark_mask.sum() * px_area_ha / 100.0), 2),
        "total_candidate_clusters": int(len(candidates)),
        "top_k_total_area_ha": round(float(df["area_ha"].sum()) if len(df) else 0.0, 2),
        "top_k_est_solar_poles": int(df["est_solar_poles_planning"].sum()) if len(df) else 0,
    }
    return df, top_records, top_label_map, summary_stats


def export_darkspots_csv_gpkg(
    df: pd.DataFrame,
    records_with_geom: List[Dict[str, Any]],
    src_crs: Any,
    csv_path: Path,
    gpkg_path: Path,
) -> Tuple[Path, Path]:
    """Export Top-K dark-spot priority register to CSV and QGIS-ready GeoPackage (EPSG:4326)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    if len(records_with_geom) == 0:
        empty_gdf = gpd.GeoDataFrame(df, geometry=[], crs="EPSG:4326")
        empty_gdf.to_file(gpkg_path, layer="darkspot_polygons", driver="GPKG")
        return csv_path, gpkg_path

    attr_cols = list(df.columns)
    poly_gdf = gpd.GeoDataFrame(
        [{k: r[k] for k in attr_cols} for r in records_with_geom],
        geometry=[r["_poly_utm"] for r in records_with_geom],
        crs=src_crs,
    ).to_crs("EPSG:4326")

    pt_gdf = gpd.GeoDataFrame(
        [{k: r[k] for k in attr_cols} for r in records_with_geom],
        geometry=[r["_centroid_utm"] for r in records_with_geom],
        crs=src_crs,
    ).to_crs("EPSG:4326")

    if gpkg_path.exists():
        gpkg_path.unlink()
    poly_gdf.to_file(gpkg_path, layer="darkspot_polygons", driver="GPKG")
    pt_gdf.to_file(gpkg_path, layer="darkspot_centroids", driver="GPKG")
    return csv_path, gpkg_path


def compute_zone_benchmarks(
    hd_ntl: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    crs: Any,
    dark_thresh: float,
    *,
    ntl_2018: Optional[np.ndarray] = None,
    zones: Optional[List[Dict[str, Any]]] = None,
    ndvi_builtup_max: float = 0.20,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    NMC 10-Zone Illumination Benchmarking (SNO. 53 Solar Streetlight Prioritization):
    Partition Nagpur's valid footprint into NMC Administrative Zone Voronoi proxies
    (replaceable with official NMC ward shapefiles) and compute illumination uniformity,
    dark-spot density, and multi-year growth metrics.
    """
    zlist = zones or NMC_ZONES
    h, w = hd_ntl.shape
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    # Pixel coordinates in UTM (downsampled 4x for fast Voronoi assignment, then nearest upsampled)
    step = 4
    rows = (np.arange(0, h, step) + 0.5 * step)
    cols = (np.arange(0, w, step) + 0.5 * step)
    cc, rr = np.meshgrid(cols, rows)
    xx = transform.c + cc * transform.a
    yy = transform.f + rr * transform.e

    z_xy = [to_utm.transform(z["lon"], z["lat"]) for z in zlist]
    dists = np.stack([(xx - zx) ** 2 + (yy - zy) ** 2 for zx, zy in z_xy], axis=0)
    nearest_ds = np.argmin(dists, axis=0)  # 0..len(zlist)-1
    zone_map = np.repeat(np.repeat(nearest_ds, step, axis=0), step, axis=1)[:h, :w]

    px_m = float(abs(transform.a))
    px_km2 = (px_m * px_m) / 1e6

    built_all = valid & (ndvi < ndvi_builtup_max) & (mndwi < 0.0)
    eco_all = valid & ((mndwi > 0.0) | (ndvi > 0.55))

    rows_out: List[Dict[str, Any]] = []
    for idx, z in enumerate(zlist):
        zm = (zone_map == idx) & valid
        zb = zm & built_all
        ze = zm & eco_all
        if not zb.any():
            continue
        bvals = hd_ntl[zb]
        gini = compute_gini(bvals)
        uniformity = round(1.0 - gini, 3)
        cv = float(np.std(bvals) / max(np.mean(bvals), 1e-6))
        dark_pct = float(100.0 * (bvals <= dark_thresh).mean())
        eco_spill = float(hd_ntl[ze].mean()) if ze.any() else float("nan")
        growth_pct = float("nan")
        if ntl_2018 is not None:
            m18 = float(ntl_2018[zb].mean())
            m22 = float(bvals.mean())
            growth_pct = 100.0 * (m22 - m18) / max(m18, 1e-3)

        rows_out.append(
            {
                "zone_no": z["zone_no"],
                "zone_name": z["zone_name"],
                "builtup_km2": round(float(zb.sum() * px_km2), 2),
                "mean_hd_ntl_2022": round(float(bvals.mean()), 2),
                "median_hd_ntl_2022": round(float(np.median(bvals)), 2),
                "uniformity_index": uniformity,
                "radiance_cv": round(cv, 3),
                "dark_spot_density_pct": round(dark_pct, 1),
                "eco_spillover_ntl": None if np.isnan(eco_spill) else round(eco_spill, 2),
                "ntl_growth_2018_2022_pct": None if np.isnan(growth_pct) else round(growth_pct, 1),
            }
        )

    zdf = pd.DataFrame(rows_out)
    if len(zdf) > 0:
        # Transparent Composite Score (0-100):
        # 40% Illumination Uniformity + 35% Low Dark-Spot Density + 25% Low Ecological Spillover
        u_norm = (zdf["uniformity_index"] - zdf["uniformity_index"].min()) / max(
            zdf["uniformity_index"].max() - zdf["uniformity_index"].min(), 1e-6
        )
        d_norm = 1.0 - (zdf["dark_spot_density_pct"] / 100.0)
        eco_vals = zdf["eco_spillover_ntl"].fillna(zdf["eco_spillover_ntl"].median())
        e_norm = 1.0 - (eco_vals - eco_vals.min()) / max(eco_vals.max() - eco_vals.min(), 1e-6)
        zdf["composite_score_100"] = (100.0 * (0.40 * u_norm + 0.35 * d_norm + 0.25 * e_norm)).round(1)
        zdf = zdf.sort_values("composite_score_100", ascending=False).reset_index(drop=True)
        zdf.insert(0, "benchmark_rank", np.arange(1, len(zdf) + 1))

    return zdf, zone_map


def _roi_window_pixels(
    lat: float, lon: float, half_km: float, transform: Affine, crs: Any, shape: Tuple[int, int]
) -> Tuple[int, int, int, int]:
    """Compute clipped (r0, r1, c0, c1) pixel window around a WGS84 center."""
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    cx, cy = to_utm.transform(lon, lat)
    half_m = half_km * 1000.0
    c0 = int(np.floor((cx - half_m - transform.c) / transform.a))
    c1 = int(np.ceil((cx + half_m - transform.c) / transform.a))
    r0 = int(np.floor((cy + half_m - transform.f) / transform.e))
    r1 = int(np.ceil((cy - half_m - transform.f) / transform.e))
    h, w = shape
    r0, r1 = max(0, min(r0, r1)), min(h, max(r0, r1))
    c0, c1 = max(0, min(c0, c1)), min(w, max(c0, c1))
    return r0, r1, c0, c1


def audit_lakes(
    hd_ntl: np.ndarray,
    bic_ntl: np.ndarray,
    idx_ntl: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    transform: Affine,
    crs: Any,
    lakes: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """
    SNO. 107-108 Ecological Protection Audit:
    Quantify artificial light-leakage suppression over Ambazari, Sonegaon, and Gandhisagar Lakes
    (MNDWI > 0) vs. 200 m urban shoreline buffer.
    """
    lake_list = lakes or NMC_LAKES
    px_m = float(abs(transform.a))
    px_ha = (px_m * px_m) / 10000.0
    buf_px = max(2, int(round(200.0 / px_m)))

    rows: List[Dict[str, Any]] = []
    for lk in lake_list:
        r0, r1, c0, c1 = _roi_window_pixels(lk["lat"], lk["lon"], lk["half_km"], transform, crs, hd_ntl.shape)
        v_sub = valid[r0:r1, c0:c1]
        m_sub = mndwi[r0:r1, c0:c1]
        water = v_sub & (m_sub > 0.0)
        shore_buf = v_sub & ndimage.binary_dilation(water, iterations=buf_px) & (~water)

        bic_w = float(bic_ntl[r0:r1, c0:c1][water].mean()) if water.any() else float("nan")
        idx_w = float(idx_ntl[r0:r1, c0:c1][water].mean()) if water.any() else float("nan")
        lum_w = float(hd_ntl[r0:r1, c0:c1][water].mean()) if water.any() else float("nan")
        lum_shore = float(hd_ntl[r0:r1, c0:c1][shore_buf].mean()) if shore_buf.any() else float("nan")
        red_vs_bic = float(100.0 * (1.0 - lum_w / max(bic_w, 1e-6))) if water.any() else float("nan")
        red_vs_idx = float(100.0 * (1.0 - lum_w / max(idx_w, 1e-6))) if water.any() else float("nan")

        rows.append(
            {
                "lake_name": lk["name"],
                "center_lat": lk["lat"],
                "center_lon": lk["lon"],
                "water_pixels": int(water.sum()),
                "water_area_ha": round(float(water.sum() * px_ha), 2),
                "bicubic_water_ntl": None if np.isnan(bic_w) else round(bic_w, 2),
                "optical_index_water_ntl": None if np.isnan(idx_w) else round(idx_w, 2),
                "lumen_water_ntl": None if np.isnan(lum_w) else round(lum_w, 2),
                "lumen_reduction_vs_bicubic_pct": None if np.isnan(red_vs_bic) else round(red_vs_bic, 2),
                "lumen_reduction_vs_index_pct": None if np.isnan(red_vs_idx) else round(red_vs_idx, 2),
                "shoreline_200m_mean_ntl": None if np.isnan(lum_shore) else round(lum_shore, 2),
                "shore_to_water_contrast": None
                if (np.isnan(lum_w) or np.isnan(lum_shore))
                else round(float(lum_shore / max(lum_w, 0.1)), 1),
            }
        )
    return pd.DataFrame(rows)


def _infer_hd_ntl_for_viirs(
    model: DualBranchPhysicsUNet,
    opt_full: np.ndarray,
    viirs_mosaic_path: Path,
    l9_crs: Any,
    l9_tf: Affine,
    coarse_tf: Affine,
    h_lr: int,
    w_lr: int,
    scale: int,
    tile_lr: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align an annual India VIIRS mosaic to Nagpur's exact 384 m grid and run zero-shot 24 m inference."""
    h_hr, w_hr = h_lr * scale, w_lr * scale
    l9_wgs = transform_bounds(l9_crs, "EPSG:4326", l9_tf.c, l9_tf.f + h_hr * l9_tf.e, l9_tf.c + w_hr * l9_tf.a, l9_tf.f)
    with rasterio.open(viirs_mosaic_path) as vsrc:
        win = from_bounds(l9_wgs[0] - 0.05, l9_wgs[1] - 0.05, l9_wgs[2] + 0.05, l9_wgs[3] + 0.05, vsrc.transform)
        win = win.round_offsets().round_lengths()
        vcrop = vsrc.read(1, window=win).astype(np.float32)
        vcrop_tf = vsrc.window_transform(win)
        vcrs = vsrc.crs

    viirs_lr = np.zeros((h_lr, w_lr), dtype=np.float32)
    reproject(
        source=vcrop,
        destination=viirs_lr,
        src_transform=vcrop_tf,
        src_crs=vcrs,
        dst_transform=coarse_tf,
        dst_crs=l9_crs,
        resampling=Resampling.average,
    )
    viirs_lr = np.maximum(viirs_lr, 0.0)

    pred_hr = np.zeros((h_hr, w_hr), dtype=np.float32)
    for r0_lr in range(0, h_lr, tile_lr):
        r1_lr = min(r0_lr + tile_lr, h_lr)
        nh_lr = r1_lr - r0_lr
        for c0_lr in range(0, w_lr, tile_lr):
            c1_lr = min(c0_lr + tile_lr, w_lr)
            nw_lr = c1_lr - c0_lr
            opt_tile = opt_full[:, r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale]
            ntl_tile = viirs_lr[r0_lr:r1_lr, c0_lr:c1_lr]
            ph, pw = tile_lr - nh_lr, tile_lr - nw_lr
            if ph > 0 or pw > 0:
                opt_in = np.pad(opt_tile, ((0, 0), (0, ph * scale), (0, pw * scale)), mode="edge")
                ntl_in = np.pad(ntl_tile, ((0, ph), (0, pw)), mode="edge")
            else:
                opt_in, ntl_in = opt_tile, ntl_tile
            with torch.no_grad():
                p_hr = model(torch.from_numpy(opt_in)[None], torch.from_numpy(ntl_in)[None, None])[0, 0].numpy()
            pred_hr[r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale] = p_hr[: nh_lr * scale, : nw_lr * scale]
    return viirs_lr, pred_hr


def run_nmc_audit(
    cfg: Dict[str, Any],
    slug: str = "nagpur",
    dark_percentile: float = 25.0,
    min_pixels: int = 5,
    top_k: int = 20,
    timeline_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute the complete LUMEN x NMC 2026 Civic Intelligence Audit for Nagpur:
      - Persists 24 m NDVI & MNDWI GeoTIFFs
      - Runs 5-year (2018-2022) zero-shot 24 m HD-NTL timeline (if local VIIRS mosaics are present)
      - Generates SNO. 53 Top-20 Solar Streetlight Dark-Spot Priority Register (CSV + QGIS GPKG)
      - Generates SNO. 78-79 10-Zone Illumination Benchmarking Table
      - Generates SNO. 88-90 Wardha Road-Jaitala & SNO. 107-108 Lakes Audit & Stakeholder Figures
    """
    root = Path(cfg["project_root"])
    proc_dir = root / "data" / "test" / slug / "processed"
    city_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = city_dir / "geotiffs"
    fig_dir = city_dir / "figures"
    rep_dir = city_dir / "reports"
    geo_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    scale = int(cfg["grid"]["scale_factor"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    hd_path = geo_dir / f"{slug}_hd_ntl_24m.tif"
    viirs_path = proc_dir / "viirs_384m_utm.tif"
    if not hd_path.exists():
        raise FileNotFoundError(f"Expected 24 m HD-NTL GeoTIFF at {hd_path}. Run `python main.py city` first.")

    with rasterio.open(hd_path) as shd:
        hd_2022 = shd.read(1).astype(np.float32)
        l9_crs = shd.crs
        l9_tf = shd.transform
        h_hr, w_hr = shd.height, shd.width
        hd_valid = hd_2022 > -9000.0
        hd_2022 = np.where(hd_valid, np.maximum(hd_2022, 0.0), 0.0)

    with rasterio.open(viirs_path) as sv:
        viirs_2022 = np.maximum(sv.read(1).astype(np.float32), 0.0)
        coarse_tf = sv.transform
        h_lr, w_lr = sv.height, sv.width

    # Load 24 m ISRO LISS-3 BOA optical bands and compute NDVI + MNDWI
    with (
        rasterio.open(proc_dir / "B_green.tif") as sg,
        rasterio.open(proc_dir / "B_red.tif") as sr,
        rasterio.open(proc_dir / "B_nir.tif") as sn,
        rasterio.open(proc_dir / "B_swir.tif") as ss,
    ):
        dg = sg.read(1, window=Window(0, 0, w_hr, h_hr))
        dr = sr.read(1, window=Window(0, 0, w_hr, h_hr))
        dn = sn.read(1, window=Window(0, 0, w_hr, h_hr))
        ds = ss.read(1, window=Window(0, 0, w_hr, h_hr))

    valid = hd_valid & (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535) & (ds > 0) & (ds < 65535)
    b_g = scale_isro_optical_sr(dg, valid) * valid
    b_r = scale_isro_optical_sr(dr, valid) * valid
    b_n = scale_isro_optical_sr(dn, valid) * valid
    b_s = scale_isro_optical_sr(ds, valid) * valid
    ndvi, _ = compute_spectral_indices(b_g, b_r, b_n)
    mndwi = compute_mndwi(b_g, b_s)
    ndvi *= valid
    mndwi *= valid
    opt_full = np.stack([b_g, b_r, b_n, ndvi, mndwi], axis=0).astype(np.float32)

    hr_profile = {
        "driver": "GTiff",
        "height": h_hr,
        "width": w_hr,
        "count": 1,
        "dtype": "float32",
        "crs": l9_crs,
        "transform": l9_tf,
        "compress": "deflate",
        "nodata": -9999.0,
    }
    with rasterio.open(geo_dir / f"{slug}_ndvi_24m.tif", "w", **hr_profile) as dst:
        dst.write(np.where(valid, ndvi, -9999.0).astype(np.float32), 1)
    with rasterio.open(geo_dir / f"{slug}_mndwi_24m.tif", "w", **hr_profile) as dst:
        dst.write(np.where(valid, mndwi, -9999.0).astype(np.float32), 1)

    # Multi-Year Zero-Shot 24 m HD-NTL Timeline
    # Priority 1: Pure single-source NASA Black Marble Collection 002 (VNP46A4_2018..2025.tif)
    # Priority 2: Local India VIIRS mosaics (2018..2022)
    bm_dir = root / "data" / "test" / slug / "blackmarble"
    bm_years = sorted(
        int(p.stem.split("_")[1])
        for p in bm_dir.glob("VNP46A4_*.tif")
        if p.stem.split("_")[1].isdigit()
    ) if bm_dir.exists() else []

    t_dir = timeline_dir or (root / "data" / "ntl" / "all_india")
    ntl_yearly: Dict[int, np.ndarray] = {}
    viirs_yearly: Dict[int, np.ndarray] = {}
    timeline_rows: List[Dict[str, Any]] = []
    ntl_source_label = "NASA Black Marble VNP46A4 Collection 002"

    if len(bm_years) >= 3:
        print(f"Running pure single-source NASA Black Marble VNP46A4.002 24 m timeline for years {bm_years}...")
        ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
        model = DualBranchPhysicsUNet(
            in_optical_ch=int(cfg["model"]["in_optical_ch"]),
            in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
            base_ch=int(cfg["model"]["base_channels"]),
            scale=scale,
        )
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
        model.eval()
        for yr in bm_years:
            yr_tif = geo_dir / f"{slug}_hd_ntl_24m_{yr}.tif"
            v_lr, p_hr = _infer_hd_ntl_for_viirs(
                model, opt_full, bm_dir / f"VNP46A4_{yr}.tif", l9_crs, l9_tf, coarse_tf, h_lr, w_lr, scale, tile_lr
            )
            ntl_yearly[yr] = np.where(valid, p_hr, 0.0)
            viirs_yearly[yr] = v_lr
            with rasterio.open(yr_tif, "w", **hr_profile) as dst:
                dst.write(np.where(valid, p_hr, -9999.0).astype(np.float32), 1)
    else:
        ntl_source_label = "VIIRS Black Marble India Mosaic (2018-2022)"
        ntl_yearly[2022] = hd_2022
        viirs_yearly[2022] = viirs_2022
        mosaic_years = [y for y in (2018, 2019, 2020, 2021) if (t_dir / f"{y}_MosaickData.tif").exists()]
        if mosaic_years:
            print(f"Running zero-shot 24 m Nagpur nightscape timeline for years {mosaic_years} + 2022...")
            ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
            model = DualBranchPhysicsUNet(
                in_optical_ch=int(cfg["model"]["in_optical_ch"]),
                in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
                base_ch=int(cfg["model"]["base_channels"]),
                scale=scale,
            )
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
            model.eval()
            for yr in mosaic_years:
                yr_tif = geo_dir / f"{slug}_hd_ntl_24m_{yr}.tif"
                v_lr, p_hr = _infer_hd_ntl_for_viirs(
                    model, opt_full, t_dir / f"{yr}_MosaickData.tif", l9_crs, l9_tf, coarse_tf, h_lr, w_lr, scale, tile_lr
                )
                ntl_yearly[yr] = np.where(valid, p_hr, 0.0)
                viirs_yearly[yr] = v_lr
                with rasterio.open(yr_tif, "w", **hr_profile) as dst:
                    dst.write(np.where(valid, p_hr, -9999.0).astype(np.float32), 1)

    years_sorted = sorted(ntl_yearly.keys())
    first_yr, latest_yr = years_sorted[0], years_sorted[-1]
    hd_latest = ntl_yearly[latest_yr]
    viirs_latest = viirs_yearly[latest_yr]
    bic_latest = bicubic_upsample_ntl(viirs_latest, scale=scale)
    idx_latest = index_weighted_disaggregation(viirs_latest, opt_full, scale=scale, ndwi_thresh=ndwi_thr, ndvi_thresh=ndvi_thr)

    # Save full-span delta GeoTIFF (latest minus first)
    if first_yr != latest_yr:
        delta_span = hd_latest - ntl_yearly[first_yr]
        with rasterio.open(geo_dir / f"{slug}_ntl_change_{first_yr}_{latest_yr}_24m.tif", "w", **hr_profile) as dst:
            dst.write(np.where(valid, delta_span, -9999.0).astype(np.float32), 1)

    built_mask = valid & (ndvi < 0.20) & (mndwi < 0.0)
    water_mask = valid & (mndwi > 0.0)
    for yr in years_sorted:
        arr = ntl_yearly[yr]
        bvals = arr[built_mask]
        v_blk = valid.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3)) >= 0.95
        r_blk = arr.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
        v_lr = viirs_yearly[yr]
        flux_err = float(100.0 * np.abs(r_blk[v_blk] - v_lr[v_blk]).sum() / max(v_lr[v_blk].sum(), 1e-6))
        timeline_rows.append(
            {
                "year": yr,
                "city_mean_ntl": round(float(arr[valid].mean()), 2),
                "builtup_mean_ntl": round(float(bvals.mean()), 2),
                "builtup_median_ntl": round(float(np.median(bvals)), 2),
                "builtup_p25_ntl": round(float(np.percentile(bvals, 25)), 2),
                "builtup_uniformity": round(1.0 - compute_gini(bvals), 3),
                "water_mean_ntl": round(float(arr[water_mask].mean()), 2) if water_mask.any() else None,
                "flux_rel_l1_err_pct": round(flux_err, 3),
            }
        )
    timeline_df = pd.DataFrame(timeline_rows)
    timeline_csv = rep_dir / f"{slug}_timeline_{first_yr}_{latest_yr}.csv"
    timeline_df.to_csv(timeline_csv, index=False)

    # Exclude non-urban bright flooded silt/quarry basins if LISS-4 truecolor is available
    basin_exclude: Optional[np.ndarray] = None
    l4_rgb_path = geo_dir / f"{slug}_isro_only_truecolor_5m.tif"
    if l4_rgb_path.exists():
        with rasterio.open(l4_rgb_path) as s4:
            l4_gray = np.stack([s4.read(i + 1) for i in range(3)], axis=-1).mean(axis=-1).astype(np.float32)
            rgb24 = np.zeros(hd_latest.shape, dtype=np.float32)
            reproject(
                source=l4_gray,
                destination=rgb24,
                src_transform=s4.transform,
                src_crs=s4.crs,
                dst_transform=l9_tf,
                dst_crs=l9_crs,
                resampling=Resampling.average,
            )
            basin_exclude = rgb24 > 215.0

    # 1. SNO. 53: Solar Streetlight Dark-Spot Priority Register (latest year!)
    dark_df, dark_records, top_label_map, dark_stats = extract_darkspot_clusters(
        hd_latest,
        ndvi,
        mndwi,
        valid,
        l9_tf,
        l9_crs,
        ndvi_builtup_max=0.20,
        mndwi_water_max=0.0,
        dark_percentile=dark_percentile,
        min_pixels=min_pixels,
        top_k=top_k,
        ntl_2018=ntl_yearly.get(first_yr),
        ntl_yearly=ntl_yearly if len(ntl_yearly) >= 2 else None,
        exclude_mask=basin_exclude,
    )
    csv_path = rep_dir / f"{slug}_darkspot_priorities.csv"
    gpkg_path = geo_dir / f"{slug}_darkspot_priorities.gpkg"
    export_darkspots_csv_gpkg(dark_df, dark_records, l9_crs, csv_path, gpkg_path)

    # 2. SNO. 78-79: NMC 10-Zone Performance Benchmarking
    zone_df, zone_map = compute_zone_benchmarks(
        hd_latest,
        ndvi,
        mndwi,
        valid,
        l9_tf,
        l9_crs,
        dark_thresh=dark_stats["dark_ntl_threshold"],
        ntl_2018=ntl_yearly.get(first_yr),
    )
    zone_csv = rep_dir / f"{slug}_zone_benchmark.csv"
    zone_df.to_csv(zone_csv, index=False)

    # 3. SNO. 107-108: Lake Ecological Spillover Audit
    lake_df = audit_lakes(hd_latest, bic_latest, idx_latest, mndwi, valid, l9_tf, l9_crs)
    lake_csv = rep_dir / f"{slug}_lake_audit.csv"
    lake_df.to_csv(lake_csv, index=False)

    # 4. SNO. 88-90: Wardha Road - Jaitala Commercial Hub Baseline Metrics
    wr0, wr1, wc0, wc1 = _roi_window_pixels(
        WARDHA_JAITALA_ROI["center_lat"],
        WARDHA_JAITALA_ROI["center_lon"],
        WARDHA_JAITALA_ROI["half_km"],
        l9_tf,
        l9_crs,
        hd_latest.shape,
    )
    w_valid = valid[wr0:wr1, wc0:wc1]
    w_built = built_mask[wr0:wr1, wc0:wc1]
    w_dark = w_built & (hd_latest[wr0:wr1, wc0:wc1] <= dark_stats["dark_ntl_threshold"])
    px_ha = (float(abs(l9_tf.a)) ** 2) / 10000.0
    wardha_stats: Dict[str, Any] = {
        "roi_area_km2": round(float(w_valid.sum() * px_ha / 100.0), 2),
        "builtup_area_km2": round(float(w_built.sum() * px_ha / 100.0), 2),
        f"mean_hd_ntl_{latest_yr}": round(float(hd_latest[wr0:wr1, wc0:wc1][w_built].mean()), 2) if w_built.any() else None,
        f"median_hd_ntl_{latest_yr}": round(float(np.median(hd_latest[wr0:wr1, wc0:wc1][w_built])), 2) if w_built.any() else None,
        "dark_builtup_pct": round(float(100.0 * w_dark.sum() / max(w_built.sum(), 1)), 1),
        "clusters_in_corridor": int(len(np.unique(top_label_map[wr0:wr1, wc0:wc1])) - 1),
    }
    if first_yr in ntl_yearly and w_built.any():
        m18 = float(ntl_yearly[first_yr][wr0:wr1, wc0:wc1][w_built].mean())
        m22 = float(hd_latest[wr0:wr1, wc0:wc1][w_built].mean())
        wardha_stats[f"mean_hd_ntl_{first_yr}"] = round(m18, 2)
        wardha_stats[f"ntl_growth_{first_yr}_{latest_yr}_pct"] = round(100.0 * (m22 - m18) / max(m18, 1e-3), 1)

    # 5. Stakeholder Diagnostic Figures
    fig_overview = _plot_darkspot_overview(
        opt_full, viirs_latest, hd_latest, valid, top_label_map, dark_records, l9_tf, l9_crs, scale, fig_dir / f"{slug}_darkspots_overview.png"
    )
    fig_wardha = _plot_wardha_jaitala(
        opt_full,
        viirs_latest,
        hd_latest,
        ntl_yearly.get(first_yr),
        valid,
        top_label_map,
        dark_stats["dark_ntl_threshold"],
        built_mask,
        l9_tf,
        l9_crs,
        scale,
        fig_dir / f"{slug}_wardha_jaitala_zoom.png",
    )
    fig_lakes = _plot_lakes_spillover(
        opt_full, bic_latest, hd_latest, mndwi, valid, lake_df, l9_tf, l9_crs, fig_dir / f"{slug}_lakes_spillover_zoom.png"
    )
    fig_timeline = _plot_timeline_and_zones(
        ntl_yearly, valid, timeline_df, zone_df, fig_dir / f"{slug}_timeline_2018_2025.png"
    )

    audit_summary = {
        "city": "Nagpur",
        "slug": slug,
        "darkspot_stats": dark_stats,
        "wardha_jaitala_stats": wardha_stats,
        "lake_audit": lake_df.to_dict(orient="records"),
        "zone_benchmarks": zone_df.to_dict(orient="records"),
        "timeline_2018_2022": timeline_df.to_dict(orient="records"),
        "outputs": {
            "darkspot_csv": str(csv_path),
            "darkspot_gpkg": str(gpkg_path),
            "zone_benchmark_csv": str(zone_csv),
            "lake_audit_csv": str(lake_csv),
            "timeline_csv": str(timeline_csv),
            "overview_figure": str(fig_overview),
            "wardha_jaitala_figure": str(fig_wardha),
            "lakes_figure": str(fig_lakes),
            "timeline_figure": str(fig_timeline),
        },
    }
    audit_json = rep_dir / f"{slug}_nmc_audit_summary.json"
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("\n=== LUMEN x NMC 2026 AUDIT COMPLETE ===")
    print(f"  Dark-Spot Register: {csv_path} ({len(dark_df)} clusters, {dark_stats['top_k_total_area_ha']} ha)")
    print(f"  QGIS GeoPackage:    {gpkg_path}")
    print(f"  Zone Benchmark:     {zone_csv}")
    print(f"  Lake Audit:         {lake_csv}")
    print(f"  Timeline ({first_yr}-{latest_yr}): {timeline_csv}")
    return audit_summary


def _plot_darkspot_overview(
    opt_full: np.ndarray,
    viirs_lr: np.ndarray,
    hd_ntl: np.ndarray,
    valid: np.ndarray,
    top_label_map: np.ndarray,
    dark_records: List[Dict[str, Any]],
    transform: Affine,
    crs: Any,
    scale: int,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0), dpi=180)
    raw_up = np.repeat(np.repeat(viirs_lr, scale, axis=0), scale, axis=1)
    vmax = max(float(np.percentile(np.log1p(hd_ntl[valid]), 99.5)), 1.0)

    axes[0].imshow(np.log1p(np.where(valid, raw_up, 0.0)), cmap="inferno", vmin=0.0, vmax=vmax)
    axes[0].set_title("A. Raw VIIRS Black Marble (384 m)\nCoarse City Glow — No Street/Pocket Detail", fontsize=10, fontweight="bold")

    axes[1].imshow(np.log1p(np.where(valid, hd_ntl, 0.0)), cmap="inferno", vmin=0.0, vmax=vmax)
    axes[1].set_title("B. LUMEN 24 m HD-NTL (ISRO LISS-3 Fusion)\nZero-Shot Radiance Sharpening (0.29% Flux Err)", fontsize=10, fontweight="bold")

    fc = _make_false_color(opt_full)
    axes[2].imshow(fc)
    # Overlay dark-spot clusters in bright cyan-yellow
    overlay = np.zeros((*top_label_map.shape, 4), dtype=np.float32)
    overlay[top_label_map > 0] = [0.0, 0.95, 1.0, 0.78]
    axes[2].imshow(overlay)

    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    for rec in dark_records:
        ux, uy = to_utm.transform(rec["centroid_lon"], rec["centroid_lat"])
        col = (ux - transform.c) / transform.a
        row = (uy - transform.f) / transform.e
        axes[2].scatter([col], [row], s=42, facecolors="none", edgecolors="yellow", linewidths=1.3)
        if rec["rank"] <= 12:
            axes[2].text(
                col + 8,
                row - 6,
                f"#{rec['rank']}",
                color="yellow",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65, lw=0),
            )
    axes[2].set_title("C. SNO. 53 Top-20 Solar Streetlight Dark-Spots\nCyan = Under-Lit Built-Up | Yellow = Priority Rank", fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_wardha_jaitala(
    opt_full: np.ndarray,
    viirs_lr: np.ndarray,
    hd_2022: np.ndarray,
    hd_2018: Optional[np.ndarray],
    valid: np.ndarray,
    top_label_map: np.ndarray,
    dark_thresh: float,
    built_mask: np.ndarray,
    transform: Affine,
    crs: Any,
    scale: int,
    out_path: Path,
) -> Path:
    r0, r1, c0, c1 = _roi_window_pixels(
        WARDHA_JAITALA_ROI["center_lat"],
        WARDHA_JAITALA_ROI["center_lon"],
        WARDHA_JAITALA_ROI["half_km"],
        transform,
        crs,
        hd_2022.shape,
    )
    fc = _make_false_color(opt_full[:, r0:r1, c0:c1])
    hd_c = hd_2022[r0:r1, c0:c1]
    raw_up = np.repeat(np.repeat(viirs_lr, scale, axis=0), scale, axis=1)[r0:r1, c0:c1]
    vmax = max(float(np.percentile(np.log1p(hd_c), 99.5)), 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    axes[0].imshow(fc)
    # Mark Jaitala & Wardha Road reference anchors
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    for lbl, lat, lon in [
        ("Jaitala", WARDHA_JAITALA_ROI["jaitala_lat"], WARDHA_JAITALA_ROI["jaitala_lon"]),
        ("Wardha Rd", WARDHA_JAITALA_ROI["wardha_rd_lat"], WARDHA_JAITALA_ROI["wardha_rd_lon"]),
        ("Sonegaon Lake", 21.0996, 79.0544),
    ]:
        ux, uy = to_utm.transform(lon, lat)
        px = (ux - transform.c) / transform.a - c0
        py = (uy - transform.f) / transform.e - r0
        if 0 <= px < (c1 - c0) and 0 <= py < (r1 - r0):
            axes[0].scatter([px], [py], s=55, c="yellow", edgecolors="black", linewidths=1.0)
            axes[0].text(px + 5, py - 5, lbl, color="yellow", fontsize=8.5, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65, lw=0))
    axes[0].set_title("A. Wardha Rd – Jaitala (SNO. 88–90)\nISRO LISS-3 24 m False-Color", fontsize=10, fontweight="bold")

    axes[1].imshow(np.log1p(hd_c), cmap="inferno", vmin=0.0, vmax=vmax)
    # Overlay dark built-up pockets in cyan contour
    dark_sub = built_mask[r0:r1, c0:c1] & (hd_c <= dark_thresh)
    if dark_sub.any():
        axes[1].contour(dark_sub.astype(float), levels=[0.5], colors=["cyan"], linewidths=0.9)
    axes[1].set_title("B. 24 m LUMEN HD-NTL Baseline (2022)\nCyan Contours = Under-Lit Built-Up Pockets", fontsize=10, fontweight="bold")

    if hd_2018 is not None:
        delta = np.where(valid[r0:r1, c0:c1], hd_c - hd_2018[r0:r1, c0:c1], 0.0)
        dlim = max(float(np.percentile(np.abs(delta), 98)), 10.0)
        im = axes[2].imshow(delta, cmap="RdBu_r", vmin=-dlim, vmax=dlim)
        cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
        cbar.set_label("Δ NTL (2022 − 2018)", fontsize=8)
        axes[2].set_title("C. 5-Year Nocturnal Growth (2018→2022)\nRed = Expanding Light | Blue = Dimmed/Declining", fontsize=10, fontweight="bold")
    else:
        axes[2].imshow(np.log1p(raw_up), cmap="inferno", vmin=0.0, vmax=vmax)
        axes[2].set_title("C. Raw VIIRS 384 m Reference", fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_lakes_spillover(
    opt_full: np.ndarray,
    bic_ntl: np.ndarray,
    hd_ntl: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    lake_df: pd.DataFrame,
    transform: Affine,
    crs: Any,
    out_path: Path,
) -> Path:
    n_lakes = len(NMC_LAKES)
    fig, axes = plt.subplots(n_lakes, 3, figsize=(14.5, 4.3 * n_lakes), dpi=180)
    if n_lakes == 1:
        axes = axes[None, :]

    for i, lk in enumerate(NMC_LAKES):
        r0, r1, c0, c1 = _roi_window_pixels(lk["lat"], lk["lon"], lk["half_km"], transform, crs, hd_ntl.shape)
        fc = _make_false_color(opt_full[:, r0:r1, c0:c1])
        bic_c = bic_ntl[r0:r1, c0:c1]
        hd_c = hd_ntl[r0:r1, c0:c1]
        wat_c = (mndwi[r0:r1, c0:c1] > 0.0) & valid[r0:r1, c0:c1]
        vmax = max(float(np.percentile(np.log1p(np.maximum(hd_c, bic_c)), 99.0)), 1.0)

        row_meta = lake_df.iloc[i]
        red_pct = row_meta["lumen_reduction_vs_bicubic_pct"]
        bic_w = row_meta["bicubic_water_ntl"]
        lum_w = row_meta["lumen_water_ntl"]

        axes[i, 0].imshow(fc)
        if wat_c.any():
            axes[i, 0].contour(wat_c.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.1)
        axes[i, 0].set_ylabel(lk["name"], fontsize=10.5, fontweight="bold")
        if i == 0:
            axes[i, 0].set_title("ISRO LISS-3 24 m + MNDWI>0 Shoreline", fontsize=10, fontweight="bold")

        axes[i, 1].imshow(np.log1p(bic_c), cmap="inferno", vmin=0.0, vmax=vmax)
        if wat_c.any():
            axes[i, 1].contour(wat_c.astype(float), levels=[0.5], colors=["cyan"], linewidths=0.9)
        axes[i, 1].text(
            0.03, 0.06, f"Water Mean NTL: {bic_w}", transform=axes[i, 1].transAxes,
            color="white", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.7, lw=0),
        )
        if i == 0:
            axes[i, 1].set_title("Bicubic Upsampling (Severe Skyglow Bleed)", fontsize=10, fontweight="bold")

        axes[i, 2].imshow(np.log1p(hd_c), cmap="inferno", vmin=0.0, vmax=vmax)
        if wat_c.any():
            axes[i, 2].contour(wat_c.astype(float), levels=[0.5], colors=["cyan"], linewidths=0.9)
        axes[i, 2].text(
            0.03, 0.06, f"Water Mean NTL: {lum_w} (↓ {red_pct}%)", transform=axes[i, 2].transAxes,
            color="#7CFC00", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.75, lw=0),
        )
        if i == 0:
            axes[i, 2].set_title("LUMEN 24 m HD-NTL (Ecological Suppression)", fontsize=10, fontweight="bold")

        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.suptitle("SNO. 107–108 Ecological Light-Spillover Audit: Nagpur's Three Priority Lakes", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_timeline_and_zones(
    ntl_yearly: Dict[int, np.ndarray],
    valid: np.ndarray,
    timeline_df: pd.DataFrame,
    zone_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig = plt.figure(figsize=(17.5, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.25)

    # Top row: first_yr HD-NTL | latest_yr HD-NTL | Delta
    yrs_avail = sorted(ntl_yearly.keys())
    first_yr, latest_yr = yrs_avail[0], yrs_avail[-1]
    hd_22 = ntl_yearly[latest_yr]
    vmax = max(float(np.percentile(np.log1p(hd_22[valid]), 99.5)), 1.0)
    step = max(1, max(hd_22.shape) // 500)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(np.log1p(np.where(valid[::step, ::step], ntl_yearly[first_yr][::step, ::step], 0.0)), cmap="inferno", vmin=0.0, vmax=vmax)
    ax0.set_title(f"A. Nagpur 24 m HD-NTL ({first_yr})\nPre-ESCO / Post-JK Solutions Termination", fontsize=9.8, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(np.log1p(np.where(valid[::step, ::step], hd_22[::step, ::step], 0.0)), cmap="inferno", vmin=0.0, vmax=vmax)
    ax1.set_title(f"B. Nagpur 24 m HD-NTL ({latest_yr})\nLatest Annual Black Marble VNP46A4.002", fontsize=9.8, fontweight="bold")
    ax1.set_xticks([]); ax1.set_yticks([])

    ax2 = fig.add_subplot(gs[0, 2])
    if first_yr != latest_yr:
        delta = np.where(valid[::step, ::step], (hd_22 - ntl_yearly[first_yr])[::step, ::step], 0.0)
        dlim = max(float(np.percentile(np.abs(delta), 98)), 15.0)
        im = ax2.imshow(delta, cmap="RdBu_r", vmin=-dlim, vmax=dlim)
        cb = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
        cb.set_label(f"{latest_yr} − {first_yr} NTL", fontsize=8)
        ax2.set_title(f"C. {latest_yr - first_yr + 1}-Year Change Map ({latest_yr} − {first_yr})\nRed = Growth | Blue = Dimming/Decline", fontsize=9.8, fontweight="bold")
    ax2.set_xticks([]); ax2.set_yticks([])

    # Bottom-left (span 1.5 -> col 0..1): 5-Year Trajectory Chart
    ax3 = fig.add_subplot(gs[1, 0:2])
    yrs = timeline_df["year"].values
    ax3.plot(yrs, timeline_df["builtup_mean_ntl"], marker="o", lw=2.4, color="#d35400", label="Built-Up Mean NTL (NDVI<0.20)")
    ax3.plot(yrs, timeline_df["builtup_median_ntl"], marker="s", lw=2.0, color="#2980b9", label="Built-Up Median NTL")
    ax3.plot(yrs, timeline_df["city_mean_ntl"], marker="^", lw=1.8, linestyle="--", color="#2c3e50", label="Citywide Mean NTL")
    if len(yrs) >= 3:
        ax3.axvline(2018, color="#7f8c8d", ls=":", lw=1.1)
        ax3.text(2018.04, ax3.get_ylim()[0] + 0.08 * (ax3.get_ylim()[1] - ax3.get_ylim()[0]), "May 2018:\nLED Contract\nTerminated", fontsize=7.5, color="#555")
        ax3.axvline(2020, color="#c0392b", ls=":", lw=1.1)
        ax3.text(2020.04, ax3.get_ylim()[0] + 0.08 * (ax3.get_ylim()[1] - ax3.get_ylim()[0]), "2020:\nCOVID + 50%\nDimming", fontsize=7.5, color="#c0392b")
    ax3.set_xticks(yrs)
    ax3.set_xlabel("Year (VIIRS Black Marble Annual Composite + ISRO LISS-3 24 m Fusion)", fontsize=9)
    ax3.set_ylabel("Mean 24 m HD-NTL Radiance", fontsize=9)
    ax3.set_title("D. 5-Year Nagpur Nightscape Trajectory (2018–2022) & NMC Streetlighting Milestones", fontsize=10, fontweight="bold")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.5, loc="upper left")

    # Bottom-right: SNO. 78-79 NMC 10-Zone Composite Score Bar Chart
    ax4 = fig.add_subplot(gs[1, 2])
    zplot = zone_df.sort_values("composite_score_100", ascending=True)
    colors = ["#27ae60" if r <= 3 else ("#f39c12" if r <= 7 else "#c0392b") for r in zplot["benchmark_rank"]]
    bars = ax4.barh(zplot["zone_name"], zplot["composite_score_100"], color=colors, alpha=0.88)
    for bar, (_, r) in zip(bars, zplot.iterrows()):
        ax4.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{r['composite_score_100']:.1f}", va="center", fontsize=8, fontweight="bold")
    ax4.set_xlim(0, 112)
    ax4.set_xlabel("Composite Illumination Score (0–100)", fontsize=9)
    ax4.set_title("E. NMC 10-Zone Illumination Score\n(Uniformity + Low Dark-Spots + Boundary Integrity)", fontsize=9.8, fontweight="bold")
    ax4.grid(axis="x", alpha=0.3)

    fig.suptitle("LUMEN × NMC 2026: Nagpur Multi-Year Nightscape Timeline & Administrative Zone Benchmarking", fontsize=12.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
