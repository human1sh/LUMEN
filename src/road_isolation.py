from __future__ import annotations

import json
import urllib.parse
import urllib.request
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
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage, stats
from shapely.geometry import LineString

NAGPUR_BBOX = (78.9752182, 21.0329736, 79.1988461, 21.2510022)


def lee_speckle_filter(sar_lin: np.ndarray, window: int = 3) -> np.ndarray:
    """
    Apply a fast local-variance Lee speckle filter to linear SAR intensity sigma0.
    Preserves sharp building/road edges while damping multiplicative radar speckle.
    """
    arr = np.maximum(np.asarray(sar_lin, dtype=np.float64), 0.0)
    mean = ndimage.uniform_filter(arr, size=window)
    sq_mean = ndimage.uniform_filter(arr ** 2, size=window)
    var = np.maximum(sq_mean - mean ** 2, 0.0)
    noise_var = float(np.median(var[mean > 0])) if np.any(mean > 0) else 0.0
    weight = np.where(var > 1e-12, np.clip(1.0 - noise_var / (var + 1e-12), 0.0, 1.0), 0.0)
    filtered = mean + weight * (arr - mean)
    return np.maximum(filtered, 0.0).astype(np.float32)


def preprocess_sar_backscatter(
    sar_path: Path,
    dst_crs: Any,
    dst_transform: Affine,
    dst_shape: Tuple[int, int],
    *,
    is_db: bool = False,
    window: int = 3,
) -> np.ndarray:
    """
    Reproject EOS-04 / RISAT SAR raster onto the 24 m optical grid, apply Lee
    speckle filtering (in linear power), and return calibrated backscatter in dB.
    """
    h, w = dst_shape
    dst = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(sar_path) as src:
        src_arr = src.read(1).astype(np.float32)
        if not is_db:
            src_arr = lee_speckle_filter(src_arr, window=window)
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
    if is_db:
        return dst
    return (10.0 * np.log10(np.maximum(dst, 1e-6))).astype(np.float32)


def compute_sar_road_likelihood(
    sar_db: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    *,
    ndvi_max: float = 0.25,
    mndwi_max: float = 0.0,
) -> np.ndarray:
    """
    Physical SAR + Optical road likelihood in [0, 1].
    Smooth flat asphalt roads exhibit low specular SAR backscatter (dark in radar),
    whereas adjacent buildings exhibit high double-bounce backscatter (bright in radar).
    Water (MNDWI > 0) and dense vegetation (NDVI >= 0.25) are masked out.
    """
    built_mask = valid & (ndvi < ndvi_max) & (mndwi <= mndwi_max) & np.isfinite(sar_db)
    if not np.any(built_mask):
        return np.zeros_like(ndvi, dtype=np.float32)

    vals = sar_db[built_mask]
    lo, hi = np.percentile(vals, [10.0, 90.0])
    # Lower dB within non-water/non-veg built-up -> higher road likelihood
    norm = np.clip((hi - sar_db) / max(hi - lo, 1e-3), 0.0, 1.0)
    return np.where(built_mask, norm, 0.0).astype(np.float32)


def fetch_osm_roads_nagpur(
    bbox: Tuple[float, float, float, float],
    cache_path: Path,
    timeout_s: int = 30,
) -> gpd.GeoDataFrame:
    """
    Fetch Nagpur arterial/collector/residential road centerlines from OSM Overpass API
    and cache locally as GeoPackage. Falls back to cache if already downloaded.
    """
    if cache_path.exists():
        return gpd.read_file(cache_path)

    min_lon, min_lat, max_lon, max_lat = bbox
    query = (
        f"[out:json][timeout:{timeout_s}];"
        f'(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified)$"]'
        f"({min_lat},{min_lon},{max_lat},{max_lon}););"
        f"out body;>;out skel qt;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://lz4.overpass-api.de/api/interpreter",
    ]
    payload: Optional[Dict[str, Any]] = None
    last_exc: Optional[Exception] = None
    for endpoint in endpoints:
        try:
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={"User-Agent": "LUMEN-RoadIsolation-NMC/0.1"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s + 5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_exc = exc
    if payload is None:
        assert last_exc is not None
        raise last_exc

    nodes = {
        el["id"]: (el["lon"], el["lat"])
        for el in payload.get("elements", [])
        if el.get("type") == "node"
    }
    rows: List[Dict[str, Any]] = []
    for el in payload.get("elements", []):
        if el.get("type") != "way":
            continue
        coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
        if len(coords) >= 2:
            rows.append(
                {
                    "osm_id": int(el["id"]),
                    "highway": el.get("tags", {}).get("highway", "unknown"),
                    "name": el.get("tags", {}).get("name", ""),
                    "geometry": LineString(coords),
                }
            )
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache_path, driver="GPKG")
    return gdf


def rasterize_roads_to_grid(
    roads_gdf: gpd.GeoDataFrame,
    dst_crs: Any,
    dst_transform: Affine,
    dst_shape: Tuple[int, int],
    *,
    buffer_m: float = 12.0,
) -> np.ndarray:
    """Rasterize road centerlines (buffered by buffer_m) onto the 24 m UTM grid."""
    if roads_gdf.empty:
        return np.zeros(dst_shape, dtype=bool)
    proj = roads_gdf.to_crs(dst_crs)
    geoms = [(g.buffer(buffer_m), 1) for g in proj.geometry if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(dst_shape, dtype=bool)
    mask = rasterize(
        geoms,
        out_shape=dst_shape,
        transform=dst_transform,
        fill=0,
        dtype="uint8",
    )
    return mask > 0


def isolate_roadway_illumination(
    hd_ntl: np.ndarray,
    road_mask: np.ndarray,
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    valid: np.ndarray,
    *,
    sar_road_prob: Optional[np.ndarray] = None,
    scale: int = 16,
) -> Dict[str, Any]:
    """
    Partition 24 m HD-NTL into roadway/thoroughfare illumination vs. non-road built-up
    and green/water surfaces. If SAR road likelihood is supplied,
    also compute a flux-conserving SAR-weighted roadway refinement.
    """
    ntl = np.maximum(np.asarray(hd_ntl, dtype=np.float32), 0.0)
    non_emit = valid & ((ndvi > 0.45) | (mndwi > 0.0))
    road_valid = valid & road_mask & (~non_emit)
    rooftop_valid = valid & (~road_mask) & (ndvi < 0.25) & (mndwi <= 0.0)

    if sar_road_prob is not None:
        # Boost flat-asphalt SAR corridors inside each (scale x scale) coarse block
        # while conserving exact coarse-block mean radiance.
        h, w = ntl.shape
        hc, wc = (h // scale) * scale, (w // scale) * scale
        sub_ntl = ntl[:hc, :wc]
        weight = np.where(road_valid[:hc, :wc], 1.0 + 0.5 * sar_road_prob[:hc, :wc], 0.85)
        weighted = sub_ntl * weight
        blk_orig = sub_ntl.reshape(hc // scale, scale, wc // scale, scale).mean(axis=(1, 3), keepdims=True)
        blk_new = weighted.reshape(hc // scale, scale, wc // scale, scale).mean(axis=(1, 3), keepdims=True)
        corr = blk_orig / np.maximum(blk_new, 1e-6)
        refined = np.array(ntl, copy=True)
        refined[:hc, :wc] = (weighted.reshape(hc // scale, scale, wc // scale, scale) * corr).reshape(hc, wc)
        ntl_use = refined
    else:
        ntl_use = ntl

    road_hd_ntl = np.where(road_valid, ntl_use, 0.0).astype(np.float32)
    total_flux = float(ntl_use[valid].sum()) + 1e-6
    road_share_pct = 100.0 * float(ntl_use[road_valid].sum()) / total_flux
    rooftop_share_pct = 100.0 * float(ntl_use[rooftop_valid].sum()) / total_flux
    non_emit_share_pct = 100.0 * float(ntl_use[non_emit].sum()) / total_flux

    return {
        "hd_ntl_refined": ntl_use,
        "road_hd_ntl": road_hd_ntl,
        "road_valid": road_valid,
        "rooftop_valid": rooftop_valid,
        "non_emit": non_emit,
        "road_share_pct": round(road_share_pct, 2),
        "rooftop_share_pct": round(rooftop_share_pct, 2),
        "non_emit_share_pct": round(non_emit_share_pct, 2),
        "road_mean_ntl": round(float(ntl_use[road_valid].mean()), 2) if road_valid.any() else 0.0,
        "rooftop_mean_ntl": round(float(ntl_use[rooftop_valid].mean()), 2) if rooftop_valid.any() else 0.0,
        "non_emit_mean_ntl": round(float(ntl_use[non_emit].mean()), 2) if non_emit.any() else 0.0,
    }


def verify_against_infrastructure_gt(
    hd_ntl: np.ndarray,
    road_valid: np.ndarray,
    non_emit: np.ndarray,
    transform: Affine,
    crs: Any,
    *,
    poles_csv: Optional[Path] = None,
    lit_thresh: float = 16.48,
) -> Dict[str, Any]:
    """
    Verify 24 m HD-NTL against reference infrastructure locations:
      1. Roadway illumination recall & road-to-green/water contrast ratio.
      2. Optional NMC streetlight pole GIS / lux-meter CSV (lat, lon, optional lux/status).
    """
    road_vals = hd_ntl[road_valid]
    non_emit_vals = hd_ntl[non_emit]
    road_mean = float(road_vals.mean()) if road_vals.size else 0.0
    non_emit_mean = float(non_emit_vals.mean()) if non_emit_vals.size else 1e-6
    road_recall_pct = 100.0 * float((road_vals >= lit_thresh).mean()) if road_vals.size else 0.0

    report: Dict[str, Any] = {
        "road_pixels": int(road_valid.sum()),
        "road_mean_ntl": round(road_mean, 2),
        "non_emit_mean_ntl": round(non_emit_mean, 2),
        "road_to_greenwater_contrast": round(road_mean / max(non_emit_mean, 1e-3), 2),
        "road_lit_recall_pct": round(road_recall_pct, 2),
        "lit_threshold_ntl": float(lit_thresh),
        "poles_gt_evaluated": False,
    }

    if poles_csv is not None and poles_csv.exists():
        df = pd.read_csv(poles_csv)
        if {"lat", "lon"}.issubset(df.columns) and len(df) > 0:
            tf_to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = tf_to_utm.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
            cols, rows = ~transform @ (xs, ys)
            ri = np.round(rows).astype(int)
            ci = np.round(cols).astype(int)
            h, w = hd_ntl.shape
            in_bounds = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
            sampled = np.where(in_bounds, hd_ntl[np.clip(ri, 0, h - 1), np.clip(ci, 0, w - 1)], np.nan)
            valid_s = np.isfinite(sampled)
            report["poles_gt_evaluated"] = True
            report["n_poles"] = int(valid_s.sum())
            report["poles_mean_ntl"] = round(float(np.nanmean(sampled)), 2) if valid_s.any() else 0.0
            report["poles_lit_hit_rate_pct"] = (
                round(100.0 * float((sampled[valid_s] >= lit_thresh).mean()), 2) if valid_s.any() else 0.0
            )
            if "lux" in df.columns and valid_s.sum() >= 3:
                lux = pd.to_numeric(df["lux"], errors="coerce").to_numpy()
                ok = valid_s & np.isfinite(lux)
                if ok.sum() >= 3:
                    rho, pval = stats.spearmanr(sampled[ok], lux[ok])
                    report["poles_lux_spearman_rho"] = round(float(rho), 3)
                    report["poles_lux_p_value"] = round(float(pval), 4)
    return report


def run_road_isolation(
    cfg: Dict[str, Any],
    *,
    slug: str = "nagpur",
    sar_tif: Optional[str] = None,
    roads_vector: Optional[str] = None,
    poles_csv: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute roadway illumination isolation & verification for Nagpur:
      1. Optional SAR speckle filtering & road likelihood.
      2. Roadway & thoroughfare illumination isolation (24 m).
      3. Ground-truth infrastructure verification & diagnostic export.
    """
    root = Path(cfg["project_root"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = out_dir / "geotiffs"
    fig_dir = out_dir / "figures"
    rep_dir = out_dir / "reports"
    proc_dir = root / "data" / "test" / slug / "processed"
    geo_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    hd_path = geo_dir / f"{slug}_hd_ntl_24m_2025.tif"
    if not hd_path.exists():
        hd_path = geo_dir / f"{slug}_hd_ntl_24m.tif"
    ndvi_path = geo_dir / f"{slug}_ndvi_24m.tif"
    mndwi_path = geo_dir / f"{slug}_mndwi_24m.tif"

    with rasterio.open(hd_path) as sh, rasterio.open(ndvi_path) as sn, rasterio.open(mndwi_path) as sm:
        hd_ntl = sh.read(1).astype(np.float32)
        ndvi = sn.read(1).astype(np.float32)
        mndwi = sm.read(1).astype(np.float32)
        crs = sh.crs
        tf = sh.transform
        shape_hw = (sh.height, sh.width)
    valid = np.isfinite(hd_ntl) & np.isfinite(ndvi) & np.isfinite(mndwi)

    # 1. Road network ingestion (local vector, Overpass API, or morphological fallback)
    road_source = "osm_overpass"
    if roads_vector:
        roads_gdf = gpd.read_file(roads_vector)
        road_source = str(roads_vector)
    else:
        cache_gpkg = proc_dir / f"{slug}_osm_roads.gpkg"
        try:
            roads_gdf = fetch_osm_roads_nagpur(NAGPUR_BBOX, cache_gpkg)
        except Exception as exc:
            print(f"[road_isolation] Overpass fetch unavailable ({exc}); using built-up corridor fallback.")
            roads_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
            road_source = "builtup_gradient_fallback"

    if not roads_gdf.empty:
        road_mask = rasterize_roads_to_grid(roads_gdf, crs, tf, shape_hw, buffer_m=12.0)
    else:
        # Fallback: linear impervious corridors (low NDVI, non-water, high local NTL gradient)
        grad = ndimage.morphological_gradient(np.clip(hd_ntl, 0.0, 500.0), size=(3, 3))
        road_mask = valid & (ndvi < 0.20) & (mndwi <= 0.0) & (grad > np.percentile(grad[valid], 65.0))

    # 2. Optional EOS-04 SAR fusion
    sar_road_prob = None
    if sar_tif and Path(sar_tif).exists():
        sar_db = preprocess_sar_backscatter(Path(sar_tif), crs, tf, shape_hw)
        sar_road_prob = compute_sar_road_likelihood(sar_db, ndvi, mndwi, valid)

    # 3. Roadway illumination isolation
    iso = isolate_roadway_illumination(
        hd_ntl, road_mask, ndvi, mndwi, valid, sar_road_prob=sar_road_prob
    )

    # Save Roadway-only 24 m HD-NTL GeoTIFF
    road_tif = geo_dir / f"{slug}_road_hd_ntl_24m.tif"
    with rasterio.open(
        road_tif,
        "w",
        driver="GTiff",
        height=shape_hw[0],
        width=shape_hw[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=tf,
        compress="deflate",
        nodata=0.0,
    ) as dst:
        dst.write(iso["road_hd_ntl"], 1)

    # 4. Ground-truth infrastructure verification
    gt_report = verify_against_infrastructure_gt(
        iso["hd_ntl_refined"],
        iso["road_valid"],
        iso["non_emit"],
        tf,
        crs,
        poles_csv=Path(poles_csv) if poles_csv else None,
    )

    # 5. Summary figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180)
    axes[0].imshow(np.log1p(np.maximum(iso["hd_ntl_refined"], 0.0)), cmap="inferno")
    axes[0].set_title(f"{slug.title()} 24 m HD-NTL (All Surfaces)", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(np.log1p(np.maximum(iso["road_hd_ntl"], 0.0)), cmap="magma")
    axes[1].set_title(
        f"Roadway-Isolated HD-NTL\n"
        f"Road Share: {iso['road_share_pct']}% | Road/Green Contrast: {gt_report['road_to_greenwater_contrast']}x",
        fontweight="bold",
    )
    axes[1].axis("off")
    plt.tight_layout()
    fig_path = fig_dir / f"{slug}_roads_gt.png"
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "road_source": road_source,
        "sar_used": sar_road_prob is not None,
        "road_share_pct": iso["road_share_pct"],
        "rooftop_share_pct": iso["rooftop_share_pct"],
        "non_emit_share_pct": iso["non_emit_share_pct"],
        "road_mean_ntl": iso["road_mean_ntl"],
        "rooftop_mean_ntl": iso["rooftop_mean_ntl"],
        "gt_verification": gt_report,
        "outputs": {
            "road_hd_ntl_tif": str(road_tif),
            "figure_png": str(fig_path),
        },
    }
    rep_path = rep_dir / f"{slug}_road_isolation_summary.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Roadway isolation complete -> {rep_path}")
    return summary
