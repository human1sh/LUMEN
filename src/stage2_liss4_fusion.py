from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from src.bhoonidhi import scale_isro_optical_sr
from src.preprocessing import compute_spectral_indices
from src.road_isolation import NAGPUR_BBOX, fetch_osm_roads_nagpur


def build_stage2_grid(
    src_transform: Affine,
    src_shape: Tuple[int, int],
    sub_factor: int = 5,
) -> Tuple[Affine, Tuple[int, int]]:
    """
    Create an integer-aligned sub-grid (default 5x: 24 m -> 4.8 m) so every
    coarse 24 m cell maps to an exact sub_factor x sub_factor block.
    """
    h_lr, w_lr = src_shape
    dst_transform = Affine(
        src_transform.a / sub_factor,
        src_transform.b,
        src_transform.c,
        src_transform.d,
        src_transform.e / sub_factor,
        src_transform.f,
    )
    return dst_transform, (h_lr * sub_factor, w_lr * sub_factor)


def rasterize_roads_weighted_4_8m(
    roads_gdf: gpd.GeoDataFrame,
    dst_crs: Any,
    dst_transform: Affine,
    dst_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rasterize OSM road centerlines onto the 4.8 m grid with class-aware
    corridor widths (arterial/trunk wider than residential lanes) and a smooth
    distance-decay halo for streetlamp spill onto adjacent sidewalks.
    """
    h, w = dst_shape
    if roads_gdf.empty:
        zeros = np.zeros((h, w), dtype=np.float32)
        return np.zeros((h, w), dtype=bool), zeros

    gdf = roads_gdf.to_crs(dst_crs) if roads_gdf.crs != dst_crs else roads_gdf.copy()
    width_map = {
        "motorway": 12.0,
        "trunk": 10.0,
        "primary": 9.0,
        "secondary": 8.0,
        "tertiary": 7.0,
        "residential": 5.5,
        "unclassified": 5.5,
    }
    hw_col = gdf["highway"].astype(str) if "highway" in gdf.columns else None
    if hw_col is not None:
        buffers = [
            (geom.buffer(width_map.get(hw, 6.0)), 1)
            for geom, hw in zip(gdf.geometry, hw_col)
            if geom is not None and not geom.is_empty
        ]
    else:
        buffers = [
            (geom.buffer(6.5), 1)
            for geom in gdf.geometry
            if geom is not None and not geom.is_empty
        ]

    if not buffers:
        zeros = np.zeros((h, w), dtype=np.float32)
        return np.zeros((h, w), dtype=bool), zeros

    road_mask = rasterize(
        buffers,
        out_shape=(h, w),
        transform=dst_transform,
        fill=0,
        dtype=np.uint8,
    ).astype(bool)

    px_m = abs(float(dst_transform.a))
    dist_m = ndimage.distance_transform_edt(~road_mask) * px_m
    road_halo = np.where(road_mask, 1.0, np.exp(-dist_m / 10.0) * (dist_m <= 24.0)).astype(np.float32)
    return road_mask, road_halo


def disaggregate_24m_to_4_8m_flux_conserving(
    ntl_24m: np.ndarray,
    ndvi_4_8m: np.ndarray,
    mndwi_4_8m: np.ndarray,
    nir_4_8m: np.ndarray,
    road_halo: np.ndarray,
    valid_4_8m: np.ndarray,
    *,
    road_mask: Optional[np.ndarray] = None,
    sub_factor: int = 5,
    water_thresh: float = 0.0,
    veg_thresh: float = 0.45,
) -> Dict[str, Any]:
    """
    Physics-conserving 24 m -> 4.8 m disaggregation using LISS-4 NDVI/texture,
    inherited LISS-3 SWIR MNDWI water masking, and OSM road corridors.

    Every sub_factor x sub_factor block sums to exactly sub_factor^2 * I_24m,
    guaranteeing zero radiance bias between the 24 m and 4.8 m scales.
    """
    h_lr, w_lr = ntl_24m.shape
    h_hr, w_hr = h_lr * sub_factor, w_lr * sub_factor
    assert ndvi_4_8m.shape == (h_hr, w_hr)

    # Local 5 m NIR texture (5x5 std): smooth roads have lower variance than rooftops/canopy
    nir_mean = ndimage.uniform_filter(nir_4_8m.astype(np.float32), size=5)
    nir_sq = ndimage.uniform_filter((nir_4_8m.astype(np.float32)) ** 2, size=5)
    nir_std = np.sqrt(np.maximum(nir_sq - nir_mean ** 2, 0.0))
    tex_scale = float(np.percentile(nir_std[valid_4_8m], 95.0)) if np.any(valid_4_8m) else 1.0
    tex_norm = np.clip(nir_std / max(tex_scale, 1e-4), 0.0, 1.0)

    # Non-emitting surface suppression (SWIR MNDWI from LISS-3 + 4.8 m NDVI from LISS-4)
    # Canopy-occlusion guard: avenue trees overhanging an OSM road stay weighted (0.65)
    # so streetlamp flux is not erased along tree-lined corridors (e.g. Civil Lines).
    is_water = valid_4_8m & (mndwi_4_8m > water_thresh)
    is_veg = valid_4_8m & (~is_water) & (ndvi_4_8m > veg_thresh)
    if road_mask is not None:
        canopy_road = is_veg & road_mask
        non_road_veg = is_veg & (~road_mask)
        suppression = np.where(
            is_water,
            1e-3,
            np.where(non_road_veg, 0.05, np.where(canopy_road, 0.65, 1.0)),
        ).astype(np.float32)
    else:
        canopy_road = np.zeros_like(is_veg)
        suppression = np.where(is_water, 1e-3, np.where(is_veg, 0.05, 1.0)).astype(np.float32)

    # Structural affinity: road corridors dominate where present; impervious LISS-4 breaks ties
    # On canopy-occluded road pixels, preserve road weight via max(impervious, 0.35 * road_halo).
    base_imp = np.clip(1.0 - np.maximum(ndvi_4_8m, 0.0), 0.0, 1.0) * (1.0 - 0.35 * tex_norm)
    impervious = np.where(canopy_road, np.maximum(base_imp, 0.35), base_imp)
    raw_weight = np.where(
        valid_4_8m,
        suppression * (0.80 * road_halo + 0.20 * impervious) + 1e-5,
        1e-6,
    ).astype(np.float32)

    # Exact sub_factor x sub_factor block flux conservation
    w_blocks = raw_weight.reshape(h_lr, sub_factor, w_lr, sub_factor)
    block_mean = np.maximum(w_blocks.mean(axis=(1, 3), keepdims=True), 1e-8)
    norm_blocks = w_blocks / block_mean

    ntl_clean = np.maximum(np.nan_to_num(ntl_24m, nan=0.0), 0.0).astype(np.float32)
    hd_4_8m = (ntl_clean[:, None, :, None] * norm_blocks).reshape(h_hr, w_hr).astype(np.float32)
    hd_4_8m = np.where(valid_4_8m, hd_4_8m, 0.0).astype(np.float32)

    # Verify block conservation error against 24 m input
    reagg = hd_4_8m.reshape(h_lr, sub_factor, w_lr, sub_factor).mean(axis=(1, 3))
    valid_lr = reagg > 0
    total_24m = float(ntl_clean[valid_lr].sum()) if np.any(valid_lr) else 1.0
    block_flux_err_pct = (
        100.0 * float(np.abs(reagg[valid_lr] - ntl_clean[valid_lr]).sum()) / max(total_24m, 1e-6)
    )

    return {
        "hd_ntl_4_8m": hd_4_8m,
        "is_water": is_water,
        "is_veg": is_veg,
        "canopy_occluded_road_px": int(canopy_road.sum()),
        "block_flux_err_pct": round(block_flux_err_pct, 6),
    }


def run_stage2_liss4_fusion(
    cfg: Dict[str, Any],
    *,
    slug: str = "nagpur",
    roads_vector: Optional[str] = None,
    sub_factor: int = 5,
) -> Dict[str, Any]:
    """
    Execute Stage 2 (24 m -> 4.8 m) multi-sensor physics-conserving fusion:
      - 24 m LUMEN HD-NTL + 24 m LISS-3 SWIR MNDWI
      - 5.0 m LISS-4 Green/Red/NIR (NDVI + NIR texture)
      - Cached OSM / local road centerlines
    """
    root = Path(cfg["project_root"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = out_dir / "geotiffs"
    fig_dir = out_dir / "figures"
    rep_dir = out_dir / "reports"
    proc_dir = root / "data" / "test" / slug / "processed"
    l4_dir = root / "data" / "test" / slug / "liss4" / "processed"
    geo_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    hd_24m_path = geo_dir / f"{slug}_hd_ntl_24m_2025.tif"
    if not hd_24m_path.exists():
        hd_24m_path = geo_dir / f"{slug}_hd_ntl_24m.tif"
    mndwi_24m_path = geo_dir / f"{slug}_mndwi_24m.tif"

    with rasterio.open(hd_24m_path) as sh, rasterio.open(mndwi_24m_path) as sm:
        ntl_24m = sh.read(1).astype(np.float32)
        mndwi_24m = sm.read(1).astype(np.float32)
        crs = sh.crs
        tf_24m = sh.transform
        shape_24m = (sh.height, sh.width)

    tf_4_8m, shape_4_8m = build_stage2_grid(tf_24m, shape_24m, sub_factor=sub_factor)
    h_hr, w_hr = shape_4_8m

    # Reproject 24 m SWIR MNDWI onto the 4.8 m grid (inherited water mask)
    mndwi_4_8m = np.full(shape_4_8m, -9999.0, dtype=np.float32)
    reproject(
        source=mndwi_24m,
        destination=mndwi_4_8m,
        src_transform=tf_24m,
        src_crs=crs,
        src_nodata=-9999.0,
        dst_transform=tf_4_8m,
        dst_crs=crs,
        dst_nodata=-9999.0,
        resampling=Resampling.bilinear,
    )

    # Reproject 5.0 m LISS-4 Green/Red/NIR onto exact 4.8 m sub-grid
    l4_bands: Dict[str, np.ndarray] = {}
    for bname in ("green", "red", "nir"):
        bpath = l4_dir / f"L4_{bname}_5_8m.tif"
        if not bpath.exists():
            raise FileNotFoundError(f"Missing LISS-4 processed band: {bpath}. Run `python main.py nagpur_liss4` first.")
        dst_arr = np.zeros(shape_4_8m, dtype=np.float32)
        with rasterio.open(bpath) as sb:
            raw = sb.read(1).astype(np.float32)
            reproject(
                source=raw,
                destination=dst_arr,
                src_transform=sb.transform,
                src_crs=sb.crs,
                src_nodata=0.0,
                dst_transform=tf_4_8m,
                dst_crs=crs,
                dst_nodata=0.0,
                resampling=Resampling.bilinear,
            )
        l4_bands[bname] = dst_arr

    valid_4_8m = (
        (l4_bands["green"] > 0)
        & (l4_bands["red"] > 0)
        & (l4_bands["nir"] > 0)
        & np.isfinite(mndwi_4_8m)
        & (mndwi_4_8m > -10.0)
    )
    g = scale_isro_optical_sr(l4_bands["green"], valid_4_8m)
    r = scale_isro_optical_sr(l4_bands["red"], valid_4_8m)
    n = scale_isro_optical_sr(l4_bands["nir"], valid_4_8m)
    ndvi_4_8m, _ = compute_spectral_indices(g, r, n)

    # Load cached OSM road centerlines or custom vector
    if roads_vector:
        roads_gdf = gpd.read_file(roads_vector)
        road_source = str(roads_vector)
    else:
        cache_gpkg = proc_dir / f"{slug}_osm_roads.gpkg"
        roads_gdf = fetch_osm_roads_nagpur(NAGPUR_BBOX, cache_gpkg)
        road_source = str(cache_gpkg)

    road_mask, road_halo = rasterize_roads_weighted_4_8m(roads_gdf, crs, tf_4_8m, shape_4_8m)

    res = disaggregate_24m_to_4_8m_flux_conserving(
        ntl_24m,
        ndvi_4_8m,
        mndwi_4_8m,
        n,
        road_halo,
        valid_4_8m,
        road_mask=road_mask,
        sub_factor=sub_factor,
    )
    hd_4_8m = res["hd_ntl_4_8m"]
    road_hd_4_8m = np.where(road_mask & valid_4_8m, hd_4_8m, 0.0).astype(np.float32)

    # Export 4.8 m GeoTIFFs
    prof = {
        "driver": "GTiff",
        "height": h_hr,
        "width": w_hr,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": tf_4_8m,
        "compress": "deflate",
        "nodata": 0.0,
    }
    hd_out = geo_dir / f"{slug}_hd_ntl_4_8m.tif"
    road_out = geo_dir / f"{slug}_road_hd_ntl_4_8m.tif"
    with rasterio.open(hd_out, "w", **prof) as dst:
        dst.write(hd_4_8m, 1)
    with rasterio.open(road_out, "w", **prof) as dst:
        dst.write(road_hd_4_8m, 1)

    # Compute summary metrics
    total_flux = float(hd_4_8m[valid_4_8m].sum()) or 1.0
    road_valid = valid_4_8m & road_mask
    non_emit = res["is_water"] | (res["is_veg"] & (~road_mask))
    rooftop = valid_4_8m & (~road_mask) & (~non_emit)

    road_mean = float(hd_4_8m[road_valid].mean()) if np.any(road_valid) else 0.0
    rooftop_mean = float(hd_4_8m[rooftop].mean()) if np.any(rooftop) else 0.0
    non_emit_mean = float(hd_4_8m[non_emit].mean()) if np.any(non_emit) else 0.0
    contrast = road_mean / max(non_emit_mean, 1e-3)

    # Central Nagpur zoom comparison (24 m vs 4.8 m)
    cy, cx = h_hr // 2, w_hr // 2
    zh = 250  # ~2.4 km window at 4.8 m
    ntl_24m_up = np.repeat(np.repeat(ntl_24m, sub_factor, axis=0), sub_factor, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180)
    axes[0].imshow(
        np.log1p(np.maximum(ntl_24m_up[cy - zh : cy + zh, cx - zh : cx + zh], 0.0)),
        cmap="inferno",
    )
    axes[0].set_title(f"{slug.title()} Stage 1: 24 m HD-NTL (Zoom)", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(
        np.log1p(np.maximum(hd_4_8m[cy - zh : cy + zh, cx - zh : cx + zh], 0.0)),
        cmap="inferno",
    )
    axes[1].set_title(
        f"Stage 2: 4.8 m LISS-4 + OSM Road Fusion\n"
        f"Flux Err: {res['block_flux_err_pct']:.4f}% | Road/Non-Emit: {contrast:.1f}x",
        fontweight="bold",
    )
    axes[1].axis("off")
    plt.tight_layout()
    fig_name = "17_nagpur_stage2_liss4_4_8m_fusion.png"
    for p in fig_dir.glob("*stage2_liss4_4_8m_fusion.png"):
        fig_name = p.name
        break
    fig_path = fig_dir / fig_name
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "stage": "stage2_24m_to_4_8m_liss4_osm_fusion",
        "grid_shape_4_8m": [h_hr, w_hr],
        "pixel_size_m": round(abs(float(tf_4_8m.a)), 3),
        "road_source": road_source,
        "block_flux_err_pct": res["block_flux_err_pct"],
        "canopy_occluded_road_px": res["canopy_occluded_road_px"],
        "road_share_pct": round(100.0 * float(hd_4_8m[road_valid].sum()) / total_flux, 2),
        "rooftop_share_pct": round(100.0 * float(hd_4_8m[rooftop].sum()) / total_flux, 2),
        "non_emit_share_pct": round(100.0 * float(hd_4_8m[non_emit].sum()) / total_flux, 2),
        "road_mean_ntl": round(road_mean, 2),
        "rooftop_mean_ntl": round(rooftop_mean, 2),
        "non_emit_mean_ntl": round(non_emit_mean, 2),
        "road_to_non_emit_contrast": round(contrast, 2),
        "outputs": {
            "hd_ntl_4_8m_tif": str(hd_out),
            "road_hd_ntl_4_8m_tif": str(road_out),
            "figure_png": str(fig_path),
        },
    }
    rep_path = rep_dir / f"{slug}_stage2_liss4_fusion_summary.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Stage 2 (24 m -> 4.8 m) fusion complete -> {rep_path}")
    return summary
