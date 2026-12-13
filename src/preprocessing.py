from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from src.bhoonidhi import compute_mndwi, scale_isro_optical_sr


def scale_landsat_sr(dn: np.ndarray, scale: float = 0.0000275, offset: float = -0.2) -> np.ndarray:
    """Convert Landsat-9 Collection 2 L2SP uint16 DN to surface reflectance in [0, 1]."""
    sr = dn.astype(np.float32) * scale + offset
    return np.clip(sr, 0.0, 1.0)


def scale_optical_band(
    dn: np.ndarray,
    sensor: str = "liss3",
    valid_mask: Optional[np.ndarray] = None,
    l9_scale: float = 0.0000275,
    l9_offset: float = -0.2,
) -> np.ndarray:
    """Scale optical DN to [0, 1] surface reflectance for ISRO LISS-3/4 BOA or Landsat-9."""
    if sensor == "landsat9":
        return scale_landsat_sr(dn, scale=l9_scale, offset=l9_offset)
    return scale_isro_optical_sr(dn, valid_mask=valid_mask)


def compute_spectral_indices(
    green: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    swir: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute NDVI = (NIR - Red)/(NIR + Red) and water index:
      - SWIR MNDWI = (Green - SWIR)/(Green + SWIR) when ISRO LISS-3 SWIR is provided
      - NDWI = (Green - NIR)/(Green + NIR) otherwise
    """
    ndvi = (nir - red) / (nir + red + eps)
    water_idx = compute_mndwi(green, swir, eps=eps) if swir is not None else (green - nir) / (green + nir + eps)
    return np.clip(ndvi, -1.0, 1.0), np.clip(water_idx, -1.0, 1.0)


def align_viirs_to_utm(cfg: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Crop India VIIRS Black Marble NTL to the ISRO LISS-3 footprint and reproject
    to the exact 16x (384 m) EPSG:32643 grid using area-weighted averaging.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])

    with rasterio.open(paths["optical_green_raw"]) as opt:
        opt_crs = opt.crs
        opt_transform = opt.transform
        opt_h, opt_w = opt.height, opt.width
        opt_wgs_bounds = transform_bounds(opt_crs, "EPSG:4326", *opt.bounds)

    h_lr = opt_h // scale
    w_lr = opt_w // scale
    coarse_transform = Affine(
        opt_transform.a * scale,
        opt_transform.b,
        opt_transform.c,
        opt_transform.d,
        opt_transform.e * scale,
        opt_transform.f,
    )

    with rasterio.open(paths["viirs_raw"]) as vsrc:
        pad = 0.05
        win = from_bounds(
            opt_wgs_bounds[0] - pad,
            opt_wgs_bounds[1] - pad,
            opt_wgs_bounds[2] + pad,
            opt_wgs_bounds[3] + pad,
            transform=vsrc.transform,
        ).round_offsets().round_lengths()
        viirs_crop = vsrc.read(1, window=win).astype(np.float32)
        viirs_crop_transform = vsrc.window_transform(win)
        viirs_crs = vsrc.crs

    viirs_coarse = np.zeros((h_lr, w_lr), dtype=np.float32)
    reproject(
        source=viirs_crop,
        destination=viirs_coarse,
        src_transform=viirs_crop_transform,
        src_crs=viirs_crs,
        dst_transform=coarse_transform,
        dst_crs=opt_crs,
        resampling=Resampling.average,
    )
    viirs_coarse = np.maximum(viirs_coarse, 0.0)

    profile = {
        "driver": "GTiff",
        "height": h_lr,
        "width": w_lr,
        "count": 1,
        "dtype": "float32",
        "crs": opt_crs,
        "transform": coarse_transform,
        "compress": "deflate",
        "nodata": -9999.0,
    }
    Path(paths["viirs_coarse"]).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(paths["viirs_coarse"], "w", **profile) as dst:
        dst.write(viirs_coarse, 1)

    return viirs_coarse, profile


def build_coarse_optical_stack(cfg: Dict[str, Any], coarse_profile: Dict[str, Any]) -> np.ndarray:
    """
    Build a coarse (16x block-averaged, 384 m) 6-band stack [Green, Red, NIR, NDVI, MNDWI, valid_frac]
    for Wald's Protocol cross-scale experiments and macro-scene diagnostics.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])
    sensor = str(cfg["physics"].get("sensor", "liss3"))
    swir_path = paths.get("optical_swir_raw")
    has_swir = bool(swir_path and Path(swir_path).exists())

    h_lr = coarse_profile["height"]
    w_lr = coarse_profile["width"]
    w_hr = w_lr * scale

    opt_coarse = np.zeros((6, h_lr, w_lr), dtype=np.float32)
    strip_lr = 32

    s_swir = rasterio.open(swir_path) if has_swir else None
    try:
        with (
            rasterio.open(paths["optical_green_raw"]) as sg,
            rasterio.open(paths["optical_red_raw"]) as sr,
            rasterio.open(paths["optical_nir_raw"]) as sn,
        ):
            for r0_lr in range(0, h_lr, strip_lr):
                r1_lr = min(r0_lr + strip_lr, h_lr)
                n_lr = r1_lr - r0_lr
                win = Window(col_off=0, row_off=r0_lr * scale, width=w_hr, height=n_lr * scale)

                dg = sg.read(1, window=win)
                dr = sr.read(1, window=win)
                dn = sn.read(1, window=win)
                ds = s_swir.read(1, window=win) if s_swir is not None else None

                valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535)
                if ds is not None:
                    valid &= (ds > 0) & (ds < 65535)

                bg = scale_optical_band(dg, sensor=sensor, valid_mask=valid) * valid
                br = scale_optical_band(dr, sensor=sensor, valid_mask=valid) * valid
                bn = scale_optical_band(dn, sensor=sensor, valid_mask=valid) * valid
                bs = (scale_optical_band(ds, sensor=sensor, valid_mask=valid) * valid) if ds is not None else None
                ndvi, water_idx = compute_spectral_indices(bg, br, bn, swir=bs)
                ndvi *= valid
                water_idx *= valid

                v_blk = valid.reshape(n_lr, scale, w_lr, scale).mean(axis=(1, 3)).astype(np.float32)
                denom = np.maximum(v_blk, 1e-6)
                for idx, arr in enumerate([bg, br, bn, ndvi, water_idx]):
                    blk_sum = arr.reshape(n_lr, scale, w_lr, scale).mean(axis=(1, 3))
                    opt_coarse[idx, r0_lr:r1_lr, :] = np.where(v_blk > 0, blk_sum / denom, 0.0)
                opt_coarse[5, r0_lr:r1_lr, :] = v_blk
    finally:
        if s_swir is not None:
            s_swir.close()

    out_profile = dict(coarse_profile)
    out_profile.update({"count": 6, "dtype": "float32"})
    with rasterio.open(paths["optical_coarse"], "w", **out_profile) as dst:
        dst.write(opt_coarse)
        dst.descriptions = ("Green", "Red", "NIR", "NDVI", "MNDWI" if has_swir else "NDWI", "valid_frac")

    return opt_coarse


def assign_spatial_splits(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Assign leak-free spatially disjoint train/val/test splits by macro-block,
    stratified by mean VIIRS NTL intensity.
    """
    seed = int(cfg["project"]["seed"])
    mb_size = int(cfg["grid"]["macro_block_tiles"])
    ratios = cfg["grid"]["split_ratios"]
    rng = np.random.default_rng(seed)

    df = df.copy()
    df["mb_row"] = df["tile_row"] // mb_size
    df["mb_col"] = df["tile_col"] // mb_size
    df["macro_block"] = df["mb_row"].astype(str) + "_" + df["mb_col"].astype(str)

    mb_stats = (
        df.groupby("macro_block", as_index=False)
        .agg(mean_ntl=("mean_ntl", "mean"), n_tiles=("tile_id", "count"))
        .sort_values("mean_ntl")
        .reset_index(drop=True)
    )

    n_strata = min(4, len(mb_stats))
    mb_stats["stratum"] = pd.qcut(mb_stats["mean_ntl"].rank(method="first"), q=n_strata, labels=False)

    block_to_split: Dict[str, str] = {}
    for _, grp in mb_stats.groupby("stratum"):
        blocks = grp["macro_block"].to_numpy().copy()
        rng.shuffle(blocks)
        n = len(blocks)
        n_test = max(1, int(round(n * ratios["test"])))
        n_val = max(1, int(round(n * ratios["val"])))
        if n_test + n_val >= n:
            n_test = 1 if n >= 3 else 0
            n_val = 1 if n >= 2 else 0
        for b in blocks[:n_test]:
            block_to_split[b] = "test"
        for b in blocks[n_test : n_test + n_val]:
            block_to_split[b] = "val"
        for b in blocks[n_test + n_val :]:
            block_to_split[b] = "train"

    df["split"] = df["macro_block"].map(block_to_split)
    return df


def extract_tiles_and_splits(
    cfg: Dict[str, Any], viirs_coarse: np.ndarray, coarse_profile: Dict[str, Any]
) -> pd.DataFrame:
    """
    Extract non-overlapping 256x256 (24 m ISRO LISS-3) / 16x16 (384 m VIIRS) tiles,
    save compact .npz files, assign leak-free macro-block splits, and export split_map.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])
    tile_hr = int(cfg["grid"]["tile_size_hr"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    assert tile_hr == tile_lr * scale
    min_valid = float(cfg["grid"]["min_valid_fraction"])
    sensor = str(cfg["physics"].get("sensor", "liss3"))
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    swir_path = paths.get("optical_swir_raw")
    has_swir = bool(swir_path and Path(swir_path).exists())

    tiles_dir = Path(paths["tiles_dir"])
    tiles_dir.mkdir(parents=True, exist_ok=True)

    h_lr, w_lr = viirs_coarse.shape
    n_tile_rows = h_lr // tile_lr
    n_tile_cols = w_lr // tile_lr

    records = []
    s_swir = rasterio.open(swir_path) if has_swir else None
    try:
        with (
            rasterio.open(paths["optical_green_raw"]) as sg,
            rasterio.open(paths["optical_red_raw"]) as sr,
            rasterio.open(paths["optical_nir_raw"]) as sn,
        ):
            for tr in range(n_tile_rows):
                r0_lr, r1_lr = tr * tile_lr, (tr + 1) * tile_lr
                r0_hr = r0_lr * scale
                for tc in range(n_tile_cols):
                    c0_lr, c1_lr = tc * tile_lr, (tc + 1) * tile_lr
                    c0_hr = c0_lr * scale

                    win = Window(col_off=c0_hr, row_off=r0_hr, width=tile_hr, height=tile_hr)
                    dg = sg.read(1, window=win)
                    dr = sr.read(1, window=win)
                    dn = sn.read(1, window=win)
                    ds = s_swir.read(1, window=win) if s_swir is not None else None

                    valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535)
                    if ds is not None:
                        valid &= (ds > 0) & (ds < 65535)
                    valid_frac = float(valid.mean())
                    if valid_frac < min_valid:
                        continue

                    bg = scale_optical_band(dg, sensor=sensor, valid_mask=valid)
                    br = scale_optical_band(dr, sensor=sensor, valid_mask=valid)
                    bn = scale_optical_band(dn, sensor=sensor, valid_mask=valid)
                    bs = scale_optical_band(ds, sensor=sensor, valid_mask=valid) if ds is not None else None
                    ndvi, water_idx = compute_spectral_indices(bg, br, bn, swir=bs)

                    optical = np.stack([bg, br, bn, ndvi, water_idx], axis=0).astype(np.float16)
                    ntl_lr = viirs_coarse[r0_lr:r1_lr, c0_lr:c1_lr].astype(np.float32)

                    tile_id = f"r{tr:02d}_c{tc:02d}"
                    tile_path = tiles_dir / f"{tile_id}.npz"
                    np.savez(
                        tile_path,
                        optical=optical,
                        ntl_lr=ntl_lr,
                        valid=valid.astype(np.uint8),
                    )

                    records.append(
                        {
                            "tile_id": tile_id,
                            "tile_row": tr,
                            "tile_col": tc,
                            "row_lr": r0_lr,
                            "col_lr": c0_lr,
                            "row_hr": r0_hr,
                            "col_hr": c0_hr,
                            "valid_frac": round(valid_frac, 4),
                            "mean_ntl": float(ntl_lr.mean()),
                            "max_ntl": float(ntl_lr.max()),
                            "water_frac": float((water_idx[valid] > ndwi_thr).mean()),
                            "veg_frac": float((ndvi[valid] > ndvi_thr).mean()),
                            "path": str(tile_path),
                        }
                    )
    finally:
        if s_swir is not None:
            s_swir.close()

    df = pd.DataFrame(records)
    df = assign_spatial_splits(df, cfg)
    df.to_csv(paths["tile_index"], index=False)

    split_code = {"train": 1, "val": 2, "test": 3}
    split_map = np.zeros((h_lr, w_lr), dtype=np.uint8)
    for _, row in df.iterrows():
        r0, c0 = int(row["row_lr"]), int(row["col_lr"])
        split_map[r0 : r0 + tile_lr, c0 : c0 + tile_lr] = split_code[row["split"]]

    sm_profile = dict(coarse_profile)
    sm_profile.update({"count": 1, "dtype": "uint8", "nodata": 0})
    with rasterio.open(paths["split_map"], "w", **sm_profile) as dst:
        dst.write(split_map, 1)

    return df


def run_preprocessing(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Run full ISRO LISS-3 BOA + VIIRS preprocessing pipeline."""
    print("[1/3] Aligning India VIIRS NTL to 16x (384 m) ISRO LISS-3 UTM grid...")
    viirs_coarse, coarse_profile = align_viirs_to_utm(cfg)
    print(f"      Saved {cfg['paths']['viirs_coarse']} | shape={viirs_coarse.shape}, max={viirs_coarse.max():.1f}")

    print("[2/3] Building 384 m ISRO LISS-3 optical stack (Green/Red/NIR/NDVI/MNDWI)...")
    opt_coarse = build_coarse_optical_stack(cfg, coarse_profile)
    print(f"      Saved {cfg['paths']['optical_coarse']} | shape={opt_coarse.shape}")

    print("[3/3] Extracting 256x256 (24 m) tiles and assigning leak-free macro-block splits...")
    df = extract_tiles_and_splits(cfg, viirs_coarse, coarse_profile)
    summary = df.groupby("split").agg(
        n_tiles=("tile_id", "count"),
        n_blocks=("macro_block", "nunique"),
        mean_ntl=("mean_ntl", "mean"),
        max_ntl=("max_ntl", "max"),
        mean_water_pct=("water_frac", lambda s: 100 * s.mean()),
        mean_veg_pct=("veg_frac", lambda s: 100 * s.mean()),
    )
    print("\n=== LEAK-FREE SPATIAL SPLIT SUMMARY (ISRO LISS-3 BOA 24 m) ===")
    print(summary.to_string())
    return df
