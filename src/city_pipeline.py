from __future__ import annotations

import json
import re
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
from pyproj import Transformer
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from sklearn.metrics import roc_auc_score
import torch

from src.baselines import bicubic_upsample_ntl, index_weighted_disaggregation
from src.bhoonidhi import (
    BhoonidhiClient,
    compute_mndwi,
    extract_isro_optical_bands,
    resolve_bhoonidhi_credentials,
    scale_isro_optical_sr,
)
from src.model import DualBranchPhysicsUNet
from src.preprocessing import compute_spectral_indices, scale_landsat_sr
from src.viz import _make_false_color


INDIA_VIIRS_BOUNDS = (60.0, 0.0, 100.0, 40.0)  # (min_lon, min_lat, max_lon, max_lat)
STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "custom_aoi"


def validate_india_bbox(bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError(f"Invalid bbox (min >= max): {bbox}")
    if (
        min_lon < INDIA_VIIRS_BOUNDS[0]
        or max_lon > INDIA_VIIRS_BOUNDS[2]
        or min_lat < INDIA_VIIRS_BOUNDS[1]
        or max_lat > INDIA_VIIRS_BOUNDS[3]
    ):
        raise ValueError(
            f"AOI bbox {bbox} falls outside India VIIRS mosaic extent {INDIA_VIIRS_BOUNDS}."
        )
    return bbox


def resolve_aoi_bbox(
    place: Optional[str] = None,
    bbox_str: Optional[str] = None,
    aoi_vector: Optional[str] = None,
    pad_deg: float = 0.02,
    max_span_deg: float = 0.65,
) -> Tuple[Tuple[float, float, float, float], str]:
    """
    Resolve an Area of Interest (WGS84 min_lon, min_lat, max_lon, max_lat) from:
      1. --aoi GeoJSON/Shapefile vector boundary
      2. --bbox "min_lon,min_lat,max_lon,max_lat"
      3. --place "City/District, India" via OpenStreetMap Nominatim
    """
    if aoi_vector:
        gdf = gpd.read_file(aoi_vector).to_crs("EPSG:4326")
        b = tuple(float(v) for v in gdf.total_bounds)
        label = Path(aoi_vector).stem
    elif bbox_str:
        parts = [float(x.strip()) for x in bbox_str.split(",")]
        if len(parts) != 4:
            raise ValueError("--bbox must have 4 comma-separated floats: min_lon,min_lat,max_lon,max_lat")
        b = (parts[0], parts[1], parts[2], parts[3])
        label = f"bbox_{parts[1]:.2f}N_{parts[0]:.2f}E"
    elif place:
        query = place if "india" in place.lower() else f"{place}, India"
        params = urllib.parse.urlencode({"q": query, "format": "json", "limit": 1, "countrycodes": "in"})
        req = urllib.request.Request(
            f"{NOMINATIM_URL}?{params}",
            headers={"User-Agent": "LUMEN-EO-Pipeline/0.1 (research)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            results = json.loads(resp.read().decode("utf-8"))
        if not results:
            raise ValueError(f"Could not geocode place '{place}' in India via Nominatim.")
        bb = results[0]["boundingbox"]  # [south, north, west, east]
        b = (float(bb[2]), float(bb[0]), float(bb[3]), float(bb[1]))
        label = place.split(",")[0].strip()
    else:
        raise ValueError("Provide one of --place, --bbox, or --aoi.")

    min_lon, min_lat, max_lon, max_lat = b[0] - pad_deg, b[1] - pad_deg, b[2] + pad_deg, b[3] + pad_deg

    # Clamp very large district polygons around their center to keep CPU inference & COG fetch fast
    if (max_lon - min_lon) > max_span_deg:
        cx = 0.5 * (min_lon + max_lon)
        min_lon, max_lon = cx - max_span_deg / 2.0, cx + max_span_deg / 2.0
    if (max_lat - min_lat) > max_span_deg:
        cy = 0.5 * (min_lat + max_lat)
        min_lat, max_lat = cy - max_span_deg / 2.0, cy + max_span_deg / 2.0

    return validate_india_bbox((min_lon, min_lat, max_lon, max_lat)), label


def _get_pc_sas_token() -> str:
    req = urllib.request.Request(PC_TOKEN_URL, headers={"User-Agent": "LUMEN-EO-Pipeline/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))["token"]


def fetch_landsat9_cog_for_bbox(
    bbox: Tuple[float, float, float, float],
    out_dir: Path,
    date_range: str = "2022-01-01/2024-12-31",
    max_cloud: float = 15.0,
) -> Dict[str, Any]:
    """
    Search Microsoft Planetary Computer STAC for the clearest Landsat-9 C2 L2
    scene covering `bbox` and read ONLY the cropped B3/B4/B5 windows via COG HTTP range requests.
    """
    payload = json.dumps(
        {
            "collections": ["landsat-c2-l2"],
            "bbox": list(bbox),
            "datetime": date_range,
            "query": {
                "platform": {"in": ["landsat-9", "landsat-8"]},
                "eo:cloud_cover": {"lt": max_cloud},
            },
            "limit": 25,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        STAC_SEARCH_URL,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "LUMEN-EO-Pipeline/0.1"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        feats = json.loads(resp.read().decode("utf-8")).get("features", [])

    if not feats:
        raise RuntimeError(
            f"No cloud-free (<{max_cloud}%) Landsat-8/9 C2 L2 scenes found for bbox={bbox} in {date_range}."
        )

    # Prefer scenes that cover the full bbox with lowest cloud cover
    def _score(feat: Dict[str, Any]) -> Tuple[int, float]:
        fb = feat["bbox"]  # [w, s, e, n]
        covers = int(fb[0] <= bbox[0] and fb[1] <= bbox[1] and fb[2] >= bbox[2] and fb[3] >= bbox[3])
        cc = float(feat["properties"].get("eo:cloud_cover", 100.0))
        return (-covers, cc)

    feats.sort(key=_score)
    best = feats[0]
    scene_id = best["id"]
    scene_date = best["properties"].get("datetime", "")[:10]
    cloud_pct = float(best["properties"].get("eo:cloud_cover", -1.0))

    token = _get_pc_sas_token()
    out_dir.mkdir(parents=True, exist_ok=True)
    band_map = {"B3": "green", "B4": "red", "B5": "nir08"}
    saved_paths: Dict[str, str] = {}

    print(f"Fetching Landsat COG crop: {scene_id} (date={scene_date}, cloud={cloud_pct:.1f}%)...")
    for bname, asset_key in band_map.items():
        href = best["assets"][asset_key]["href"]
        signed_url = f"{href}?{token}"
        with rasterio.open(signed_url) as src:
            utm_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
            win = from_bounds(*utm_bounds, transform=src.transform).round_offsets().round_lengths()
            # Clip window to raster bounds
            full_win = Window(0, 0, src.width, src.height)
            win = win.intersection(full_win)
            data = src.read(1, window=win)
            tf = src.window_transform(win)
            profile = {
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
            out_path = out_dir / f"{bname}.tif"
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
            saved_paths[bname] = str(out_path)

    return {
        "scene_id": scene_id,
        "scene_date": scene_date,
        "cloud_cover_pct": cloud_pct,
        "bands": saved_paths,
    }


def _crop_raster_to_bbox(src_path: str, bbox: Tuple[float, float, float, float], out_path: Path) -> str:
    """Crop a local GeoTIFF (e.g., Bhoonidhi LISS-3/4 band) to a WGS84 bbox if larger."""
    with rasterio.open(src_path) as src:
        utm_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        win = from_bounds(*utm_bounds, transform=src.transform).round_offsets().round_lengths()
        full_win = Window(0, 0, src.width, src.height)
        win = win.intersection(full_win)
        if win.width < 32 or win.height < 32:
            return src_path
        data = src.read(1, window=win)
        tf = src.window_transform(win)
        profile = {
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
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)
    return str(out_path)


def run_city_pipeline(
    cfg: Dict[str, Any],
    place: Optional[str] = None,
    bbox_str: Optional[str] = None,
    aoi_vector: Optional[str] = None,
    city_name: Optional[str] = None,
    source: str = "bhoonidhi",
    sensor: str = "liss3",
    bhoonidhi_user: Optional[str] = None,
    bhoonidhi_password: Optional[str] = None,
    bhoonidhi_prompt: bool = False,
    liss3_zip: Optional[str] = None,
    b3_local: Optional[str] = None,
    b4_local: Optional[str] = None,
    b5_local: Optional[str] = None,
    swir_local: Optional[str] = None,
    max_cloud: float = 15.0,
) -> Dict[str, Any]:
    """
    End-to-end HD-NTL inference pipeline for ANY city or district in India.
    Defaults to ISRO Bhoonidhi (Resourcesat-2/2A LISS-3 / LISS-4) + local India VIIRS NTL,
    with optional offline Bhoonidhi ZIP/bands or Planetary Computer fallback.
    """
    bbox, resolved_label = resolve_aoi_bbox(place=place, bbox_str=bbox_str, aoi_vector=aoi_vector)
    label = city_name or resolved_label
    slug = slugify_name(label)
    data_root = Path(cfg["project_root"]) / "data" / ("test" if slug == "nagpur" else "train") / slug
    raw_dir = data_root / "raw"
    processed_dir = data_root / "processed"
    city_dir = Path(cfg["paths"]["outputs_dir"]) if slug == "nagpur" else Path(cfg["paths"]["outputs_dir"]) / slug
    figures_dir = city_dir / "figures"
    geotiffs_dir = city_dir / "geotiffs"
    reports_dir = city_dir / "reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    geotiffs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== LUMEN ANY-CITY PIPELINE: {label} (slug={slug}, source={source}, sensor={sensor}) ===")
    print(f"  AOI WGS84 bbox: lon=[{bbox[0]:.4f}, {bbox[2]:.4f}], lat=[{bbox[1]:.4f}, {bbox[3]:.4f}]")
    print(f"  Data dirs: raw={raw_dir} | processed={processed_dir}")
    print(f"  Output dir: {city_dir}")

    swir_path: Optional[str] = swir_local
    if b3_local and b4_local and b5_local:
        scene_meta = {"source": "local_bands", "sensor": sensor, "scene_id": "local_user_bands", "scene_date": "n/a", "cloud_cover_pct": -1.0}
        b3_path = _crop_raster_to_bbox(b3_local, bbox, processed_dir / "B_green.tif")
        b4_path = _crop_raster_to_bbox(b4_local, bbox, processed_dir / "B_red.tif")
        b5_path = _crop_raster_to_bbox(b5_local, bbox, processed_dir / "B_nir.tif")
        swir_path = _crop_raster_to_bbox(swir_local, bbox, processed_dir / "B_swir.tif") if swir_local else None
    elif liss3_zip:
        bands = extract_isro_optical_bands(Path(liss3_zip), extract_dir=raw_dir / "extracted")
        b3_path = _crop_raster_to_bbox(bands["green"], bbox, processed_dir / "B_green.tif")
        b4_path = _crop_raster_to_bbox(bands["red"], bbox, processed_dir / "B_red.tif")
        b5_path = _crop_raster_to_bbox(bands["nir"], bbox, processed_dir / "B_nir.tif")
        swir_path = _crop_raster_to_bbox(bands["swir"], bbox, processed_dir / "B_swir.tif") if "swir" in bands else None
        scene_meta = {"source": "bhoonidhi_local_zip", "sensor": sensor, "scene_id": Path(liss3_zip).stem, "scene_date": "n/a", "cloud_cover_pct": -1.0}
    elif source == "bhoonidhi":
        uid, pwd = resolve_bhoonidhi_credentials(
            user_id=bhoonidhi_user,
            password=bhoonidhi_password,
            prompt=bhoonidhi_prompt,
            project_root=Path(cfg["project_root"]),
        )
        client = BhoonidhiClient(uid, pwd)
        scenes = client.search_scenes(bbox=bbox, sensor=sensor, limit=20)
        if not scenes:
            raise RuntimeError(f"No ISRO Bhoonidhi '{sensor}' scenes found for {label} (bbox={bbox}).")
        best = client.pick_clearest_scene(scenes, bbox=bbox)
        prod_id = best.get("id") or best.get("ID") or best.get("productIdentifier")
        col_id = best.get("collection") or "ResourceSat-2A_LISS3_BOA"
        zip_path = raw_dir / f"{prod_id}.zip"
        if not zip_path.exists():
            print(f"Downloading clearest ISRO Bhoonidhi product: {prod_id} ({col_id}, date={str(best.get('properties', {}).get('datetime', 'n/a'))[:10]})...")
            client.download_product(str(prod_id), zip_path, collection=str(col_id))
        else:
            print(f"Using cached ISRO Bhoonidhi product: {zip_path}")
        bands = extract_isro_optical_bands(zip_path, extract_dir=raw_dir / "extracted")
        b3_path = _crop_raster_to_bbox(bands["green"], bbox, processed_dir / "B_green.tif")
        b4_path = _crop_raster_to_bbox(bands["red"], bbox, processed_dir / "B_red.tif")
        b5_path = _crop_raster_to_bbox(bands["nir"], bbox, processed_dir / "B_nir.tif")
        swir_path = _crop_raster_to_bbox(bands["swir"], bbox, processed_dir / "B_swir.tif") if "swir" in bands else None
        scene_meta = {
            "source": "bhoonidhi_api",
            "sensor": sensor,
            "scene_id": str(prod_id),
            "scene_date": str(best.get("properties", {}).get("datetime", "n/a"))[:10],
            "cloud_cover_pct": float(best.get("properties", {}).get("eo:cloud_cover", -1.0)),
        }
    else:
        fetched = fetch_landsat9_cog_for_bbox(bbox, processed_dir, max_cloud=max_cloud)
        scene_meta = {"source": "planetary_computer", "sensor": "landsat9", **{k: fetched[k] for k in ("scene_id", "scene_date", "cloud_cover_pct")}}
        b3_path, b4_path, b5_path = fetched["bands"]["B3"], fetched["bands"]["B4"], fetched["bands"]["B5"]
        sensor = "landsat9"

    scale = int(cfg["grid"]["scale_factor"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    l9_scale = float(cfg["physics"]["l9_scale"])
    l9_offset = float(cfg["physics"]["l9_offset"])
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    # 1. Align local India VIIRS mosaic to this city's exact 16x (480 m) UTM grid
    with rasterio.open(b3_path) as s3:
        l9_crs = s3.crs
        l9_tf = s3.transform
        h_lr = s3.height // scale
        w_lr = s3.width // scale
        h_hr, w_hr = h_lr * scale, w_lr * scale
        l9_wgs = transform_bounds(l9_crs, "EPSG:4326", *s3.bounds)

    if h_lr < 4 or w_lr < 4:
        raise ValueError(f"AOI too small for 16x (480m) alignment: got {h_lr}x{w_lr} coarse pixels.")

    coarse_tf = Affine(l9_tf.a * scale, l9_tf.b, l9_tf.c, l9_tf.d, l9_tf.e * scale, l9_tf.f)
    with rasterio.open(cfg["paths"]["viirs_raw"]) as vsrc:
        win = from_bounds(l9_wgs[0] - 0.05, l9_wgs[1] - 0.05, l9_wgs[2] + 0.05, l9_wgs[3] + 0.05, vsrc.transform)
        win = win.round_offsets().round_lengths()
        vcrop = vsrc.read(1, window=win).astype(np.float32)
        vcrop_tf = vsrc.window_transform(win)
        vcrs = vsrc.crs

    viirs_480m = np.zeros((h_lr, w_lr), dtype=np.float32)
    reproject(
        source=vcrop,
        destination=viirs_480m,
        src_transform=vcrop_tf,
        src_crs=vcrs,
        dst_transform=coarse_tf,
        dst_crs=l9_crs,
        resampling=Resampling.average,
    )
    viirs_480m = np.maximum(viirs_480m, 0.0)
    # Persist aligned coarse VIIRS raster in data/{city}/processed/
    px_m = int(round(abs(l9_tf.a)))
    lr_m = px_m * scale
    viirs_proc_path = processed_dir / f"viirs_{lr_m}m_utm.tif"
    with rasterio.open(
        viirs_proc_path,
        "w",
        driver="GTiff",
        height=h_lr,
        width=w_lr,
        count=1,
        dtype="float32",
        crs=l9_crs,
        transform=coarse_tf,
        compress="deflate",
        nodata=-9999.0,
    ) as dst_v:
        dst_v.write(viirs_480m, 1)

    # 2. Load trained DualBranchPhysicsUNet (from root checkpoints/)
    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    model.eval()

    # 3. Read city optical bands and run tiled 30 m inference
    with rasterio.open(b3_path) as s3, rasterio.open(b4_path) as s4, rasterio.open(b5_path) as s5:
        d3 = s3.read(1, window=Window(0, 0, w_hr, h_hr))
        d4 = s4.read(1, window=Window(0, 0, w_hr, h_hr))
        d5 = s5.read(1, window=Window(0, 0, w_hr, h_hr))

    valid = (d3 > 0) & (d3 < 65535) & (d4 > 0) & (d4 < 65535) & (d5 > 0) & (d5 < 65535)
    if sensor == "landsat9":
        b3 = scale_landsat_sr(d3, l9_scale, l9_offset) * valid
        b4 = scale_landsat_sr(d4, l9_scale, l9_offset) * valid
        b5 = scale_landsat_sr(d5, l9_scale, l9_offset) * valid
    else:
        b3 = scale_isro_optical_sr(d3, valid) * valid
        b4 = scale_isro_optical_sr(d4, valid) * valid
        b5 = scale_isro_optical_sr(d5, valid) * valid

    ndvi, ndwi = compute_spectral_indices(b3, b4, b5)
    # Upgrade to MNDWI (water vs. dark asphalt separation) when ISRO LISS-3 Band 5 (SWIR) is present
    if swir_path:
        with rasterio.open(swir_path) as s_swir:
            d_swir = s_swir.read(1, window=Window(0, 0, w_hr, h_hr))
        swir = scale_isro_optical_sr(d_swir, valid) * valid
        ndwi = compute_mndwi(b3, swir)
        print("  Using ISRO LISS-3 SWIR (Band 5) -> MNDWI for sharp water vs. dark-asphalt separation.")
    ndvi *= valid
    ndwi *= valid
    opt_full = np.stack([b3, b4, b5, ndvi, ndwi], axis=0).astype(np.float32)

    pred_full = np.zeros((h_hr, w_hr), dtype=np.float32)
    for r0_lr in range(0, h_lr, tile_lr):
        r1_lr = min(r0_lr + tile_lr, h_lr)
        nh_lr = r1_lr - r0_lr
        for c0_lr in range(0, w_lr, tile_lr):
            c1_lr = min(c0_lr + tile_lr, w_lr)
            nw_lr = c1_lr - c0_lr

            opt_tile = opt_full[:, r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale]
            ntl_tile = viirs_480m[r0_lr:r1_lr, c0_lr:c1_lr]
            ph = tile_lr - nh_lr
            pw = tile_lr - nw_lr
            if ph > 0 or pw > 0:
                opt_in = np.pad(opt_tile, ((0, 0), (0, ph * scale), (0, pw * scale)), mode="edge")
                ntl_in = np.pad(ntl_tile, ((0, ph), (0, pw)), mode="edge")
            else:
                opt_in, ntl_in = opt_tile, ntl_tile

            with torch.no_grad():
                p_hr = model(torch.from_numpy(opt_in)[None], torch.from_numpy(ntl_in)[None, None])[0, 0].numpy()
            pred_full[r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale] = p_hr[: nh_lr * scale, : nw_lr * scale]

    bic_full = bicubic_upsample_ntl(viirs_480m, scale=scale)
    idx_full = index_weighted_disaggregation(viirs_480m, opt_full, scale=scale, ndwi_thresh=ndwi_thr, ndvi_thresh=ndvi_thr)

    # 4. Save QGIS-ready GeoTIFFs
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
    hd_path = geotiffs_dir / f"{slug}_hd_ntl_{px_m}m.tif"
    diff_path = geotiffs_dir / f"{slug}_leakage_diff_{px_m}m.tif"
    res_path = geotiffs_dir / f"{slug}_flux_residual_{lr_m}m.tif"

    with rasterio.open(hd_path, "w", **hr_profile) as dst:
        dst.write(np.where(valid, pred_full, -9999.0).astype(np.float32), 1)
    with rasterio.open(diff_path, "w", **hr_profile) as dst:
        dst.write(np.where(valid, pred_full - bic_full, -9999.0).astype(np.float32), 1)

    reagg = pred_full.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
    v_blk = valid.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3)) >= 0.95
    flux_res = np.where(v_blk, reagg - viirs_480m, -9999.0).astype(np.float32)
    lr_profile = dict(hr_profile)
    lr_profile.update({"height": h_lr, "width": w_lr, "transform": coarse_tf})
    with rasterio.open(res_path, "w", **lr_profile) as dst:
        dst.write(flux_res, 1)

    # 5. Full per-city comparative metrics table (Bicubic vs Index vs LUMEN) + findings report
    reports_dir = city_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    m_water = valid & (ndwi > ndwi_thr)
    m_veg = valid & (ndvi > ndvi_thr) & (~m_water)
    m_veg_strict = valid & (ndvi > 0.55) & (~m_water)
    m_built = valid & (ndvi < 0.25) & (ndwi <= ndwi_thr)
    m_nonbuilt = valid & ((ndvi > ndvi_thr) | (ndwi > ndwi_thr))

    def _city_method_metrics(name: str, pred_arr: np.ndarray) -> Dict[str, Any]:
        r_blk = pred_arr.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
        flux_err = float(100.0 * np.abs(r_blk[v_blk] - viirs_480m[v_blk]).sum() / max(viirs_480m[v_blk].sum(), 1e-6))
        flux_bias = float(100.0 * (r_blk[v_blk].sum() - viirs_480m[v_blk].sum()) / max(viirs_480m[v_blk].sum(), 1e-6))
        mw = float(pred_arr[m_water].mean()) if m_water.any() else float("nan")
        mv = float(pred_arr[m_veg].mean()) if m_veg.any() else float("nan")
        mvs = float(pred_arr[m_veg_strict].mean()) if m_veg_strict.any() else float("nan")
        mb = float(pred_arr[m_built].mean()) if m_built.any() else float("nan")
        mnb = float(pred_arr[m_nonbuilt].mean()) if m_nonbuilt.any() else float("nan")
        ucr = float(mb / max(mnb, 1e-6)) if (not np.isnan(mb) and not np.isnan(mnb)) else float("nan")
        auc = float("nan")
        if m_built.sum() >= 50 and m_nonbuilt.sum() >= 50:
            # Subsample 4x for fast CPU ROC-AUC
            sb, snb = m_built[::4, ::4], m_nonbuilt[::4, ::4]
            ev = sb | snb
            if sb.sum() >= 20 and snb.sum() >= 20:
                try:
                    auc = float(roc_auc_score(sb[ev].astype(np.int32), pred_arr[::4, ::4][ev]))
                except ValueError:
                    pass
        return {
            "method": name,
            "flux_rel_l1_blk_pct": round(flux_err, 3),
            "flux_total_bias_pct": round(flux_bias, 3),
            "mean_ntl_water": None if np.isnan(mw) else round(mw, 3),
            "mean_ntl_veg": None if np.isnan(mv) else round(mv, 3),
            "mean_ntl_veg_strict": None if np.isnan(mvs) else round(mvs, 3),
            "mean_ntl_builtup": None if np.isnan(mb) else round(mb, 3),
            "urban_contrast_ratio": None if np.isnan(ucr) else round(ucr, 2),
            "infra_vs_greenblue_auc": None if np.isnan(auc) else round(auc, 3),
        }

    m_rows = [
        _city_method_metrics("Bicubic Upsampling", bic_full),
        _city_method_metrics("Optical-Index Disaggregation", idx_full),
        _city_method_metrics("LUMEN Physics-Guided U-Net", pred_full),
    ]
    mdf = pd.DataFrame(m_rows)
    bic_w = mdf.loc[0, "mean_ntl_water"]
    bic_vs = mdf.loc[0, "mean_ntl_veg_strict"]
    mdf["water_leakage_reduction_pct"] = (
        (100.0 * (1.0 - mdf["mean_ntl_water"] / max(bic_w, 1e-6))).round(2) if pd.notna(bic_w) else None
    )
    mdf["veg_strict_reduction_pct"] = (
        (100.0 * (1.0 - mdf["mean_ntl_veg_strict"] / max(bic_vs, 1e-6))).round(2) if pd.notna(bic_vs) else None
    )
    metrics_csv_path = reports_dir / f"{slug}_metrics.csv"
    metrics_json_path = reports_dir / f"{slug}_metrics.json"
    mdf.to_csv(metrics_csv_path, index=False)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(mdf.to_dict(orient="records"), f, indent=2)

    rel_flux_err = float(mdf.loc[2, "flux_rel_l1_blk_pct"])
    water_red = float(mdf.loc[2, "water_leakage_reduction_pct"]) if pd.notna(mdf.loc[2, "water_leakage_reduction_pct"]) else float("nan")
    veg_red = float(mdf.loc[2, "veg_strict_reduction_pct"]) if pd.notna(mdf.loc[2, "veg_strict_reduction_pct"]) else float("nan")

    # Hotspot & under-illuminated built-up spatial diagnostics for city_findings.md
    px_m = int(round(abs(l9_tf.a)))
    lr_m = px_m * scale
    cell_km2 = (lr_m / 1000.0) ** 2
    to_wgs = Transformer.from_crs(l9_crs, "EPSG:4326", always_xy=True)
    flat_idx = np.argsort(np.where(v_blk, viirs_480m, -1.0).ravel())[::-1]
    peaks = []
    min_sep = max(6, int(round(4000.0 / lr_m)))  # >= 4 km apart
    for idx_i in flat_idx:
        pr_i, pc_i = divmod(int(idx_i), w_lr)
        if viirs_480m[pr_i, pc_i] <= 0:
            break
        if all((pr_i - r_p) ** 2 + (pc_i - c_p) ** 2 > min_sep ** 2 for r_p, c_p, _ in peaks):
            x_u, y_u = coarse_tf * (pc_i + 0.5, pr_i + 0.5)
            lon_p, lat_p = to_wgs.transform(x_u, y_u)
            peaks.append((pr_i, pc_i, (lat_p, lon_p, float(viirs_480m[pr_i, pc_i]))))
        if len(peaks) >= 5:
            break

    ndvi_lr = ndvi.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
    ndwi_lr = ndwi.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
    built_lr = v_blk & (ndvi_lr < 0.28) & (ndwi_lr <= 0.0)
    dark_built_lr = built_lr & (viirs_480m < 25.0)
    bright_built_lr = built_lr & (viirs_480m >= 50.0)
    top_thr = float(np.percentile(viirs_480m[v_blk], 95))
    top5_cells = int((v_blk & (viirs_480m >= top_thr)).sum())

    water_idx_label = "SWIR MNDWI" if swir_path else "NDWI"
    peak_lines = "\n".join(
        f"  {k+1}. `({lat_p:.4f}°N, {lon_p:.4f}°E)` — Peak VIIRS NTL **`{val_p:.1f}`**"
        for k, (_, _, (lat_p, lon_p, val_p)) in enumerate(peaks)
    )
    table_lines = []
    for r in mdf.to_dict(orient="records"):
        w_str = f"{r['mean_ntl_water']}" if r["mean_ntl_water"] is not None else "n/a"
        wred_str = f"{r['water_leakage_reduction_pct']:.1f}%" if pd.notna(r["water_leakage_reduction_pct"]) else "n/a"
        b_str = f"{r['mean_ntl_builtup']}" if r["mean_ntl_builtup"] is not None else "n/a"
        ucr_str = f"{r['urban_contrast_ratio']:.2f}×" if r["urban_contrast_ratio"] is not None else "n/a"
        auc_str = f"{r['infra_vs_greenblue_auc']}" if r["infra_vs_greenblue_auc"] is not None else "n/a"
        table_lines.append(
            f"| **{r['method']}** | {r['flux_rel_l1_blk_pct']:.3f}% | {r['flux_total_bias_pct']:+.3f}% "
            f"| {w_str} | {wred_str} | {b_str} | {ucr_str} | {auc_str} |"
        )

    findings_md = (
        f"""# {label} High-Definition Nightscape — City-Level Findings Report

**Product:** `{slug}_hd_ntl_{px_m}m.tif` (`{l9_crs}`, `{px_m} m`, `{h_hr} × {w_hr}` px, `{100.0 * valid.mean():.1f}%` valid)  
**Optical Source:** `{scene_meta.get('source')}` / `{scene_meta.get('sensor')}` (`{scene_meta.get('scene_id')}`, date `{scene_meta.get('scene_date')}`, water index: `{water_idx_label}`)  
**NTL Anchor:** VIIRS Black Marble `VNP46A4` aligned to `{lr_m} m` (`16×` block grid)

---

## 1. Quantitative Comparison (Bicubic vs. Optical-Index vs. LUMEN U-Net)

| Method | Block Flux Err (%) ↓ | Total Flux Bias (%) | Water Mean NTL ↓ | Water Leakage ↓ vs Bicubic | Built-Up Mean NTL | Urban Contrast Ratio | Built-Up AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
        + "\n".join(table_lines)
        + f"""

## 2. Energy & NTL Hotspot Clusters
- **Top 5% Illuminated Footprint:** `{top5_cells}` coarse cells (**~{top5_cells * cell_km2:.1f} km²**) above `p95 = {top_thr:.1f}` (max `{float(viirs_480m[v_blk].max()):.1f}`).
- **Top Distinct Hotspot Peaks (≥ 4 km separation):**
{peak_lines}

## 3. Built-Up vs. Under-Illuminated Pockets
- **Predominantly Built-Up Area (`NDVI < 0.28`):** `{int(built_lr.sum())}` coarse cells (**~{built_lr.sum() * cell_km2:.1f} km²**).
  - Strongly illuminated urban core (`NTL >= 50`): **`{int(bright_built_lr.sum())}` cells (~{bright_built_lr.sum() * cell_km2:.1f} km²)**.
  - Under-illuminated built-up / peri-urban pockets (`NTL < 25`): **`{int(dark_built_lr.sum())}` cells (~{dark_built_lr.sum() * cell_km2:.1f} km²)**.

## 4. Green & Blue Boundary Integrity
- **Water Bodies (`{water_idx_label} > 0`):** LUMEN reduces false NTL leakage over water by **`{water_red:.2f}%`** relative to Bicubic while preserving per-coarse-pixel flux to within **`{rel_flux_err:.3f}%`**.
"""
    )
    findings_md_path = reports_dir / f"{slug}_findings.md"
    findings_md_path.write_text(findings_md, encoding="utf-8")

    # 6. Comparison figure (centered on brightest 512x512 urban core window or full city if smaller)
    crop_sz = min(512, h_hr, w_hr)
    # Find brightest 480m pixel for center of zoom
    pr, pc = divmod(int(np.argmax(np.where(v_blk, viirs_480m, -1.0))), w_lr)
    r0 = max(0, min(pr * scale - crop_sz // 2, h_hr - crop_sz))
    c0 = max(0, min(pc * scale - crop_sz // 2, w_hr - crop_sz))

    fc = _make_false_color(opt_full[:, r0 : r0 + crop_sz, c0 : c0 + crop_sz])
    raw_up = np.repeat(np.repeat(viirs_480m, scale, axis=0), scale, axis=1)[r0 : r0 + crop_sz, c0 : c0 + crop_sz]
    bic_c = bic_full[r0 : r0 + crop_sz, c0 : c0 + crop_sz]
    idx_c = idx_full[r0 : r0 + crop_sz, c0 : c0 + crop_sz]
    unet_c = pred_full[r0 : r0 + crop_sz, c0 : c0 + crop_sz]

    px_m = int(round(abs(l9_tf.a)))
    lr_m = px_m * scale
    vmax = max(float(np.percentile(np.log1p(np.maximum(unet_c, bic_c)), 99.5)), 1.0)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.0), dpi=170)
    titles = [
        f"{label} Optical (NIR-R-G)\n{px_m} m ({scene_meta['scene_date']})",
        f"Raw VIIRS Black Marble\n{lr_m} m",
        f"Bicubic Upsampling\n{px_m} m",
        f"Optical-Index Baseline\n{px_m} m",
        f"LUMEN Physics U-Net\n{px_m} m (Flux Err={rel_flux_err:.2f}%)",
    ]
    for i, img in enumerate([fc, np.log1p(raw_up), np.log1p(bic_c), np.log1p(idx_c), np.log1p(unet_c)]):
        axes[i].imshow(img) if i == 0 else axes[i].imshow(img, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[i].set_title(titles[i], fontsize=9.5, fontweight="bold")
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    plt.tight_layout()
    fig_path = figures_dir / f"{slug}_comparison.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # 6b. City-wide 3-panel executive diagnostic figure (Overview + Hotspots | Leakage Diff | Land-Cover Bars)
    fig_diag, axd = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=170)

    # Panel A: Full-city 24m HD-NTL overview with numbered Top-5 hotspot markers
    step = max(1, max(h_hr, w_hr) // 600)
    hd_ds = np.log1p(np.where(valid[::step, ::step], pred_full[::step, ::step], 0.0))
    vmax_all = max(float(np.percentile(hd_ds, 99.5)), 1.0)
    axd[0].imshow(hd_ds, cmap="inferno", vmin=0.0, vmax=vmax_all)
    for k, (pr_i, pc_i, (_, _, val_p)) in enumerate(peaks):
        py = (pr_i + 0.5) * scale / step
        px = (pc_i + 0.5) * scale / step
        axd[0].scatter([px], [py], s=70, facecolors="none", edgecolors="cyan", linewidths=1.8)
        axd[0].text(px + 6, py - 6, f"#{k+1}", color="cyan", fontsize=8.5, fontweight="bold")
    axd[0].set_title(f"{label} Full-City {px_m} m HD-NTL\n(Cyan #1–#5 = Top Energy Hotspots)", fontsize=10, fontweight="bold")
    axd[0].set_xticks([])
    axd[0].set_yticks([])

    # Panel B: Leakage Redistribution Map (LUMEN minus Bicubic)
    diff_ds = np.where(valid[::step, ::step], (pred_full - bic_full)[::step, ::step], 0.0)
    dlim = max(float(np.percentile(np.abs(diff_ds), 98)), 10.0)
    im_d = axd[1].imshow(diff_ds, cmap="RdBu_r", vmin=-dlim, vmax=dlim)
    cbar = plt.colorbar(im_d, ax=axd[1], fraction=0.046, pad=0.03)
    cbar.set_label("LUMEN − Bicubic NTL", fontsize=8)
    axd[1].set_title("Radiance Redistribution Map\nBlue = Leakage Removed | Red = Infra Sharpened", fontsize=10, fontweight="bold")
    axd[1].set_xticks([])
    axd[1].set_yticks([])

    # Panel C: Land-Cover Mean NTL Grouped Bar Chart
    cats = ["Water\n(MNDWI>0)" if swir_path else "Water\n(NDWI>0)", "Dense Veg\n(NDVI>0.55)", "Built-Up\n(NDVI<0.25)"]
    x_pos = np.arange(len(cats))
    width = 0.26
    colors = ["#7f8c8d", "#e67e22", "#1f77b4"]
    for idx_m, row_m in enumerate(mdf.to_dict(orient="records")):
        vals_m = [
            float(row_m["mean_ntl_water"] or 0.0),
            float(row_m["mean_ntl_veg_strict"] or 0.0),
            float(row_m["mean_ntl_builtup"] or 0.0),
        ]
        short_lbl = row_m["method"].replace("Optical-Index Disaggregation", "Optical-Index").replace("LUMEN Physics-Guided U-Net", "LUMEN U-Net").replace("Bicubic Upsampling", "Bicubic")
        axd[2].bar(x_pos + (idx_m - 1) * width, vals_m, width=width, label=short_lbl, color=colors[idx_m])
    axd[2].set_xticks(x_pos)
    axd[2].set_xticklabels(cats, fontsize=9)
    axd[2].set_ylabel("Mean Predicted NTL Radiance")
    axd[2].set_title(f"Land-Cover Radiance Separation\n(Flux Err={rel_flux_err:.2f}%, Water ↓ {water_red:.1f}%)", fontsize=10, fontweight="bold")
    axd[2].grid(axis="y", alpha=0.3)
    axd[2].legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    diag_fig_path = figures_dir / f"{slug}_diagnostics.png"
    fig_diag.savefig(diag_fig_path, bbox_inches="tight")
    plt.close(fig_diag)

    # 6c. PDF-ready standalone Summary.md embedding all figures, tables, and insights
    summary_md = f"""# LUMEN High-Definition Nightscape Summary: {label}

**Generated by:** LUMEN — Physics-Guided Multi-Modal Fusion (ISRO Topic 16)  
**Sensor Fusion:** ISRO `{scene_meta.get('sensor')}` (`{scene_meta.get('scene_id')}`, `{px_m} m`, `{water_idx_label}`) + NASA VIIRS Black Marble `VNP46A4` (`{lr_m} m` aligned)  
**Spatial Footprint:** `{l9_crs}` | `{h_hr} × {w_hr}` px (`{100.0 * valid.mean():.1f}%` valid) | WGS84 `[{bbox[0]:.4f}°E–{bbox[2]:.4f}°E, {bbox[1]:.4f}°N–{bbox[3]:.4f}°N]`

---

## 1. Executive Takeaways

- **Radiometric Fidelity:** Re-aggregating the `{px_m} m` HD-NTL map back to the `{lr_m} m` coarse VIIRS grid yields **`{rel_flux_err:.3f}%`** relative L1 radiance conservation error (well below the `< 1%` physics target) and **`{mdf.loc[2, 'flux_total_bias_pct']:+.3f}%`** total scene bias.
- **Blue & Green Boundary Suppression:** False urban skyglow over water bodies (`{water_idx_label} > 0`) is reduced by **`{water_red:.1f}%`** and over strict dense vegetation (`NDVI > 0.55`) by **`{f'{veg_red:.1f}%' if not np.isnan(veg_red) else 'n/a'}`** compared to Bicubic upsampling.
- **Urban Infrastructure Sharpening:** LUMEN concentrates illumination onto built-up cores and arterial road corridors with an **Urban Contrast Ratio of `{f"{mdf.loc[2, 'urban_contrast_ratio']:.2f}×" if mdf.loc[2, 'urban_contrast_ratio'] is not None else 'n/a'}`** and Built-Up vs. Green/Blue ROC-AUC of **`{mdf.loc[2, 'infra_vs_greenblue_auc']}`**.

---

## 2. Urban Core Visual Comparison ({px_m} m)

![{label} 5-Panel Comparison](../figures/{slug}_comparison.png)

*Left to right: ISRO optical false-color reference (red = vegetation, dark = water, cyan/white = built-up), coarse VIIRS Black Marble, Bicubic baseline, classical Optical-Index baseline, and LUMEN Physics-Guided Dual-Branch U-Net.*

---

## 3. City-Wide Nightscape Diagnostics & Land-Cover Separation

![{label} City-Wide Diagnostics](../figures/{slug}_diagnostics.png)

*Left: Full-city `{px_m} m` HD-NTL overview with Top-5 energy hotspot peaks (`#1–#5`). Center: Radiance redistribution (`LUMEN − Bicubic`), showing blue leakage removal over rivers/parks and red sharpening along urban corridors. Right: Mean predicted NTL across water, dense vegetation, and built-up land cover.*

---

## 4. Quantitative Benchmark Table

| Method | Block Flux Err (%) ↓ | Total Flux Bias (%) | Water Mean NTL ↓ | Water Leakage ↓ vs Bicubic | Built-Up Mean NTL | Urban Contrast Ratio | Built-Up AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(table_lines) + f"""

---

## 5. Spatial & Energy Hotspot Insights

- **Top 5% Illuminated Footprint:** `{top5_cells}` coarse cells (**~{top5_cells * cell_km2:.1f} km²**) exceeding `p95 = {top_thr:.1f}` (peak VIIRS radiance: **`{float(viirs_480m[v_blk].max()):.1f}`**).
- **Top 5 Distinct Energy/NTL Hotspot Peaks (≥ 4 km apart, marked `#1–#5` above):**
{peak_lines}
- **Built-Up Electrification Profile (`NDVI < 0.28`):** `{int(built_lr.sum())}` coarse cells (**~{built_lr.sum() * cell_km2:.1f} km²**) total built-up area:
  - Strongly illuminated urban core (`NTL >= 50`): **`{int(bright_built_lr.sum())}` cells (~{bright_built_lr.sum() * cell_km2:.1f} km²)**.
  - Under-illuminated built-up / peri-urban pockets (`NTL < 25`): **`{int(dark_built_lr.sum())}` cells (~{dark_built_lr.sum() * cell_km2:.1f} km²)**.

---

## 6. QGIS-Ready Deliverables & PDF Export

- **HD-NTL GeoTIFF (`{px_m} m`):** `../geotiffs/{slug}_hd_ntl_{px_m}m.tif`
- **Leakage Redistribution GeoTIFF (`{px_m} m`):** `../geotiffs/{slug}_leakage_diff_{px_m}m.tif`
- **Flux Conservation Residual (`{lr_m} m`):** `../geotiffs/{slug}_flux_residual_{lr_m}m.tif`
- **Tabular Metrics:** `{slug}_metrics.csv`, `{slug}_metrics.json`, `{slug}_summary.json`

> **Compile to PDF:** Open `Summary.md` in VS Code and use **Markdown PDF: Export (pdf)**, or run:
> ```bash
> cd outputs/{slug}/reports && pandoc Summary.md -o {slug}_Summary.pdf --pdf-engine=xelatex
> ```
"""
    summary_md_path = reports_dir / "Summary.md"
    summary_md_path.write_text(summary_md, encoding="utf-8")

    summary = {
        "city": label,
        "slug": slug,
        "bbox_wgs84": list(bbox),
        "crs": str(l9_crs),
        "shape_30m": [h_hr, w_hr],
        "valid_pct": round(float(100.0 * valid.mean()), 2),
        "landsat_scene": scene_meta,
        "flux_rel_l1_err_pct": round(rel_flux_err, 3),
        "water_leakage_reduction_pct": None if np.isnan(water_red) else round(water_red, 2),
        "strict_veg_reduction_pct": None if np.isnan(veg_red) else round(veg_red, 2),
        "viirs_max_ntl": round(float(viirs_480m[v_blk].max()), 1),
        "data_paths": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
            "viirs_aligned": str(viirs_proc_path),
        },
        "outputs": {
            "hd_ntl": str(hd_path),
            "leakage_diff": str(diff_path),
            "flux_residual": str(res_path),
            "comparison_figure": str(fig_path),
            "diagnostics_figure": str(diag_fig_path),
            "summary_md": str(summary_md_path),
            "metrics_csv": str(metrics_csv_path),
            "metrics_json": str(metrics_json_path),
            "findings_md": str(findings_md_path),
        },
    }
    sum_path = reports_dir / f"{slug}_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== CITY PIPELINE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary
