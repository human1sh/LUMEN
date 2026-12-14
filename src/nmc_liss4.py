from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from src.bhoonidhi import extract_isro_optical_bands, scale_isro_optical_sr
from src.preprocessing import compute_spectral_indices

NAGPUR_BBOX = (78.9752182, 21.0329736, 79.1988461, 21.2510022)

# Four highest-priority street-level engineering zoom sites for 5.8 m LISS-4 inspection
PRIORITY_5_8M_ZOOMS: List[Dict[str, Any]] = [
    {"title": "1. Gandhibagh Dark-Spot #1 (Zone 6)\nSPMDI=65.6 | Dense Heritage Lanes", "lat": 21.15455, "lon": 79.09904, "half_m": 650.0},
    {"title": "2. Mangalwari Critical Pocket (Zone 10)\nSPMDI=71.8 (#1 Neglect) | -14.6 NTL/yr", "lat": 21.14906, "lon": 79.10632, "half_m": 650.0},
    {"title": "3. Mankapur Square Blackspot\n50% Under-Lit Built-Up | -14.7% (2018-25)", "lat": 21.18781, "lon": 79.07909, "half_m": 750.0},
    {"title": "4. Hingna T-Point Blackspot\n-31.4% Darkening (2018-25) | 25% Dark", "lat": 21.12306, "lon": 79.03780, "half_m": 750.0},
]


def _stretch_uint8(band: np.ndarray, mask: np.ndarray, p_lo: float = 1.5, p_hi: float = 98.5, gamma: float = 0.90) -> np.ndarray:
    lo, hi = np.percentile(band[mask], [p_lo, p_hi])
    norm = np.clip((band - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    norm = np.power(norm, gamma)
    return np.where(mask, (norm * 255.0).astype(np.uint8), 0)


def _crop_band_to_bbox(src_path: Path, bbox: Tuple[float, float, float, float], out_path: Path) -> Path:
    with rasterio.open(src_path) as src:
        utm_b = transform_bounds("EPSG:4326", src.crs, *bbox)
        win = from_bounds(*utm_b, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, src.width, src.height))
        data = src.read(1, window=win)
        tf = src.window_transform(win)
        prof = {
            "driver": "GTiff",
            "height": int(win.height),
            "width": int(win.width),
            "count": 1,
            "dtype": str(data.dtype),
            "crs": src.crs,
            "transform": tf,
            "compress": "deflate",
            "nodata": 0,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(data, 1)
    return out_path


def run_nagpur_liss4_repurpose(cfg: Dict[str, Any], slug: str = "nagpur") -> Dict[str, Any]:
    """
    Repurpose Nagpur's 5.8 m ISRO ResourceSat-2A LISS-4 optical bands alongside LISS-3 (24 m):
      1. Crop 5.8 m Green/Red/NIR bands to Nagpur AOI
      2. Export native full-resolution 5.8 m FCC (NIR-R-G) & Optical Pseudo-RGB (PNG + GeoTIFF)
      3. Export 5.8 m NDVI GeoTIFF for sharp residential-lane vs. tree-canopy separation
      4. Fuse 24 m LUMEN 2025 HD-NTL & Dark-Spot polygons onto 5.8 m LISS-4 for street-level zoom panels
    """
    root = Path(cfg["project_root"])
    l4_raw = root / "data" / "test" / slug / "liss4" / "raw"
    l4_proc = root / "data" / "test" / slug / "liss4" / "processed"
    city_dir = Path(cfg["paths"]["outputs_dir"])
    fig_dir = city_dir / "figures"
    geo_dir = city_dir / "geotiffs"
    rep_dir = city_dir / "reports"
    l4_proc.mkdir(parents=True, exist_ok=True)

    extracted = l4_raw / "extracted"
    if not extracted.exists():
        zips = sorted(l4_raw.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"No LISS-4 ZIP or extracted directory found in {l4_raw}")
        bands = extract_isro_optical_bands(zips[0], extract_dir=extracted)
    else:
        bands = extract_isro_optical_bands(extracted)

    bg_p = _crop_band_to_bbox(Path(bands["green"]), NAGPUR_BBOX, l4_proc / "L4_green_5_8m.tif")
    br_p = _crop_band_to_bbox(Path(bands["red"]), NAGPUR_BBOX, l4_proc / "L4_red_5_8m.tif")
    bn_p = _crop_band_to_bbox(Path(bands["nir"]), NAGPUR_BBOX, l4_proc / "L4_nir_5_8m.tif")

    with rasterio.open(bg_p) as sg, rasterio.open(br_p) as sr, rasterio.open(bn_p) as sn:
        dg = sg.read(1)
        dr = sr.read(1)
        dn = sn.read(1)
        crs = sg.crs
        tf = sg.transform
        h, w = sg.height, sg.width
        base_prof = sg.profile.copy()

    valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535)
    g = scale_isro_optical_sr(dg, valid)
    r = scale_isro_optical_sr(dr, valid)
    n = scale_isro_optical_sr(dn, valid)
    ndvi, _ = compute_spectral_indices(g, r, n)

    # 1. Native Full-Res 5.8 m False-Color Composite (NIR - Red - Green)
    fcc = np.stack([_stretch_uint8(n, valid), _stretch_uint8(r, valid), _stretch_uint8(g, valid)], axis=-1)
    fcc_png = fig_dir / f"{slug}_liss4_fcc_fullres_5_8m.png"
    Image.fromarray(fcc).save(fcc_png, compress_level=1)

    # 2. Pure-ISRO 5.0 m Natural-Color RGB (reuse calibrated pure-ISRO GeoTIFF if present)
    isro_rgb_tif = geo_dir / f"{slug}_isro_only_truecolor_5m.tif"
    isro_rgb_png = fig_dir / f"{slug}_isro_only_truecolor_5m.png"
    if isro_rgb_tif.exists():
        with rasterio.open(isro_rgb_tif) as srgb:
            rgb = np.stack([srgb.read(i + 1) for i in range(3)], axis=-1)
    else:
        r_nat = r
        g_nat = 0.72 * g + 0.28 * n
        b_nat = np.clip(0.85 * g - 0.25 * r, 0.0, 1.0)
        rgb = np.stack(
            [
                _stretch_uint8(r_nat, valid, gamma=0.88),
                _stretch_uint8(g_nat, valid, gamma=0.88),
                _stretch_uint8(b_nat, valid, gamma=0.88),
            ],
            axis=-1,
        )
        Image.fromarray(rgb).save(isro_rgb_png, compress_level=1)
        rgb_prof_init = dict(base_prof, count=3, dtype="uint8", nodata=0, compress="deflate")
        with rasterio.open(isro_rgb_tif, "w", **rgb_prof_init) as dst:
            for i in range(3):
                dst.write(rgb[..., i], i + 1)

    # Save QGIS-ready 5.0 m GeoTIFFs (FCC, NDVI)
    rgb_prof = dict(base_prof, count=3, dtype="uint8", nodata=0, compress="deflate")
    fcc_tif = geo_dir / f"{slug}_liss4_fcc_5_8m.tif"
    with rasterio.open(fcc_tif, "w", **rgb_prof) as dst:
        for i in range(3):
            dst.write(fcc[..., i], i + 1)

    ndvi_tif = geo_dir / f"{slug}_liss4_ndvi_5_8m.tif"
    ndvi_prof = dict(base_prof, count=1, dtype="float32", nodata=-9999.0, compress="deflate")
    with rasterio.open(ndvi_tif, "w", **ndvi_prof) as dst:
        dst.write(np.where(valid, ndvi, -9999.0).astype(np.float32), 1)

    # 3. Reproject latest 24 m HD-NTL (2025 if available, else 2022) onto 5.8 m LISS-4 grid for street-level overlays
    hd_src_path = geo_dir / f"{slug}_hd_ntl_24m_2025.tif"
    if not hd_src_path.exists():
        hd_src_path = geo_dir / f"{slug}_hd_ntl_24m.tif"
    hd_5_8m = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(hd_src_path) as shd:
        src_arr = shd.read(1).astype(np.float32)
        src_arr = np.where(src_arr > -9000.0, np.maximum(src_arr, 0.0), 0.0)
        reproject(
            source=src_arr,
            destination=hd_5_8m,
            src_transform=shd.transform,
            src_crs=shd.crs,
            dst_transform=tf,
            dst_crs=crs,
            resampling=Resampling.bilinear,
        )

    # Quantify 5.8 m impervious built-up & road area (NDVI < 0.20) vs 24 m LISS-3
    px_m = float(abs(tf.a))
    built_5_8m = valid & (ndvi < 0.20)
    built_5_8m_km2 = float(built_5_8m.sum() * (px_m ** 2) / 1e6)
    dark_thr = float(np.percentile(hd_5_8m[built_5_8m], 25.0)) if built_5_8m.any() else 0.0

    # 4. Street-Level 5.8 m Engineering Zoom Panels (2x2 grid)
    gpkg_path = geo_dir / f"{slug}_darkspot_priorities.gpkg"
    ds_gdf = gpd.read_file(gpkg_path, layer="darkspot_polygons").to_crs(crs) if gpkg_path.exists() else None
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 13.5), dpi=180)
    for ax, z in zip(axes.ravel(), PRIORITY_5_8M_ZOOMS):
        ux, uy = to_utm.transform(z["lon"], z["lat"])
        half = z["half_m"]
        c0 = max(0, int(np.floor((ux - half - tf.c) / tf.a)))
        c1 = min(w, int(np.ceil((ux + half - tf.c) / tf.a)))
        r0 = max(0, int(np.floor((uy + half - tf.f) / tf.e)))
        r1 = min(h, int(np.ceil((uy - half - tf.f) / tf.e)))

        ax.imshow(rgb[r0:r1, c0:c1])
        # Overlay under-lit 5.8 m built-up/road pixels in bright cyan-red contour
        sub_dark = built_5_8m[r0:r1, c0:c1] & (hd_5_8m[r0:r1, c0:c1] <= dark_thr)
        if sub_dark.any():
            overlay = np.zeros((r1 - r0, c1 - c0, 4), dtype=np.float32)
            overlay[sub_dark] = [0.0, 0.95, 1.0, 0.42]
            ax.imshow(overlay)

        # Plot center marker & dark-spot polygon outlines
        cx_px = (ux - tf.c) / tf.a - c0
        cy_px = (uy - tf.f) / tf.e - r0
        ax.scatter([cx_px], [cy_px], s=90, facecolors="none", edgecolors="yellow", linewidths=2.0)
        if ds_gdf is not None and len(ds_gdf) > 0:
            for _, row in ds_gdf.iterrows():
                geom = row.geometry
                polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
                for poly in polys:
                    xs, ys = poly.exterior.xy
                    pxs = (np.array(xs) - tf.c) / tf.a - c0
                    pys = (np.array(ys) - tf.f) / tf.e - r0
                    if (pxs.max() >= 0 and pxs.min() <= (c1 - c0) and pys.max() >= 0 and pys.min() <= (r1 - r0)):
                        ax.plot(pxs, pys, color="#ff3b30", lw=1.8)
        ax.set_title(z["title"], fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "ISRO ResourceSat-2A LISS-4 (5.8 m) Street-Level Engineering Zooms\n"
        "Cyan Tint = Under-Lit 5.8 m Roads/Built-Up | Red Outline = SNO. 53 Dark-Spot Polygons | Yellow = Site Center",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    zoom_png = fig_dir / f"{slug}_liss4_5_8m_priority_zooms.png"
    fig.savefig(zoom_png, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "sensor": "ISRO ResourceSat-2A LISS-4 MX70 (L2)",
        "pixel_size_m": round(px_m, 2),
        "shape_hw": [h, w],
        "valid_pct": round(float(100.0 * valid.mean()), 2),
        "impervious_5_8m_area_km2": round(built_5_8m_km2, 2),
        "dark_threshold_p25_ntl": round(dark_thr, 2),
        "outputs": {
            "fcc_png": str(fcc_png),
            "rgb_png": str(isro_rgb_png),
            "fcc_tif": str(fcc_tif),
            "rgb_tif": str(isro_rgb_tif),
            "ndvi_tif": str(ndvi_tif),
            "priority_zooms_png": str(zoom_png),
        },
    }
    with open(rep_dir / f"{slug}_liss4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ISRO LISS-4 (5.8 m) REPURPOSING COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary
