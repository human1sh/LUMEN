from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import rasterio
from rasterio.windows import Window
import torch

from src.baselines import bicubic_upsample_ntl
from src.model import DualBranchPhysicsUNet
from src.preprocessing import compute_spectral_indices, scale_optical_band


def run_full_scene_inference(cfg: Dict[str, Any]) -> Dict[str, str]:
    """
    Tiled full-scene 24 m HD-NTL inference over the full ISRO LISS-3 BOA Delhi NCR
    footprint (EPSG:32643), keeping peak RAM < 600 MB.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    sensor = str(cfg["physics"].get("sensor", "liss3"))
    swir_path = paths.get("optical_swir_raw")
    has_swir = bool(swir_path and Path(swir_path).exists())

    ckpt_path = Path(paths["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    model.eval()

    with rasterio.open(paths["viirs_coarse"]) as vs:
        viirs_coarse = vs.read(1).astype(np.float32)
        viirs_profile = vs.profile
        h_lr, w_lr = viirs_coarse.shape

    h_hr, w_hr = h_lr * scale, w_lr * scale
    with rasterio.open(paths["optical_green_raw"]) as sg:
        opt_crs = sg.crs
        opt_transform = sg.transform

    out_dir = Path(paths["geotiffs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    hd_ntl_path = out_dir / "delhi_ncr_isro_hd_ntl_24m.tif"
    leak_diff_path = out_dir / "delhi_ncr_isro_leakage_diff_24m.tif"
    flux_res_path = out_dir / "delhi_ncr_isro_flux_residual_384m.tif"

    hr_profile = {
        "driver": "GTiff",
        "height": h_hr,
        "width": w_hr,
        "count": 1,
        "dtype": "float32",
        "crs": opt_crs,
        "transform": opt_transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "nodata": -9999.0,
    }

    reagg_lr = np.full((h_lr, w_lr), -9999.0, dtype=np.float32)
    print(f"Running tiled full-scene 24 m ISRO LISS-3 inference ({h_hr}x{w_hr} px)...")

    s_swir = rasterio.open(swir_path) if has_swir else None
    try:
        with (
            rasterio.open(paths["optical_green_raw"]) as sg,
            rasterio.open(paths["optical_red_raw"]) as sr,
            rasterio.open(paths["optical_nir_raw"]) as sn,
            rasterio.open(hd_ntl_path, "w", **hr_profile) as dst_hd,
            rasterio.open(leak_diff_path, "w", **hr_profile) as dst_diff,
        ):
            for r0_lr in range(0, h_lr, tile_lr):
                r1_lr = min(r0_lr + tile_lr, h_lr)
                nh_lr = r1_lr - r0_lr
                nh_hr = nh_lr * scale
                r0_hr = r0_lr * scale

                for c0_lr in range(0, w_lr, tile_lr):
                    c1_lr = min(c0_lr + tile_lr, w_lr)
                    nw_lr = c1_lr - c0_lr
                    nw_hr = nw_lr * scale
                    c0_hr = c0_lr * scale

                    win = Window(col_off=c0_hr, row_off=r0_hr, width=nw_hr, height=nh_hr)
                    dg = sg.read(1, window=win)
                    dr = sr.read(1, window=win)
                    dn = sn.read(1, window=win)
                    ds = s_swir.read(1, window=win) if s_swir is not None else None

                    valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535)
                    if ds is not None:
                        valid &= (ds > 0) & (ds < 65535)
                    if not valid.any():
                        nodata_blk = np.full((nh_hr, nw_hr), -9999.0, dtype=np.float32)
                        dst_hd.write(nodata_blk, 1, window=win)
                        dst_diff.write(nodata_blk, 1, window=win)
                        continue

                    bg = scale_optical_band(dg, sensor=sensor, valid_mask=valid) * valid
                    br = scale_optical_band(dr, sensor=sensor, valid_mask=valid) * valid
                    bn = scale_optical_band(dn, sensor=sensor, valid_mask=valid) * valid
                    bs = (scale_optical_band(ds, sensor=sensor, valid_mask=valid) * valid) if ds is not None else None
                    ndvi, water_idx = compute_spectral_indices(bg, br, bn, swir=bs)
                    ndvi *= valid
                    water_idx *= valid

                    opt = np.stack([bg, br, bn, ndvi, water_idx], axis=0).astype(np.float32)
                    ntl_lr = viirs_coarse[r0_lr:r1_lr, c0_lr:c1_lr].astype(np.float32)

                    pad_h_lr = (tile_lr - nh_lr) if nh_lr < tile_lr else 0
                    pad_w_lr = (tile_lr - nw_lr) if nw_lr < tile_lr else 0
                    if pad_h_lr > 0 or pad_w_lr > 0:
                        opt_in = np.pad(opt, ((0, 0), (0, pad_h_lr * scale), (0, pad_w_lr * scale)), mode="edge")
                        ntl_in = np.pad(ntl_lr, ((0, pad_h_lr), (0, pad_w_lr)), mode="edge")
                    else:
                        opt_in, ntl_in = opt, ntl_lr

                    with torch.no_grad():
                        pred_hr = model(
                            torch.from_numpy(opt_in)[None],
                            torch.from_numpy(ntl_in)[None, None],
                        )[0, 0].numpy()
                    pred_hr = pred_hr[:nh_hr, :nw_hr]

                    bic_hr = bicubic_upsample_ntl(ntl_lr, scale=scale)[:nh_hr, :nw_hr]
                    diff_hr = pred_hr - bic_hr

                    v_blk = valid.reshape(nh_lr, scale, nw_lr, scale).mean(axis=(1, 3))
                    p_blk = pred_hr.reshape(nh_lr, scale, nw_lr, scale).mean(axis=(1, 3))
                    reagg_lr[r0_lr:r1_lr, c0_lr:c1_lr] = np.where(v_blk >= 0.95, p_blk - ntl_lr, -9999.0)

                    dst_hd.write(np.where(valid, pred_hr, -9999.0).astype(np.float32), 1, window=win)
                    dst_diff.write(np.where(valid, diff_hr, -9999.0).astype(np.float32), 1, window=win)
    finally:
        if s_swir is not None:
            s_swir.close()

    res_profile = dict(viirs_profile)
    res_profile.update({"dtype": "float32", "nodata": -9999.0, "compress": "deflate"})
    with rasterio.open(flux_res_path, "w", **res_profile) as dst_res:
        dst_res.write(reagg_lr, 1)

    print(f"Saved QGIS-ready 24 m ISRO GeoTIFFs:\n  - {hd_ntl_path}\n  - {leak_diff_path}\n  - {flux_res_path}")
    return {
        "hd_ntl_24m": str(hd_ntl_path),
        "leakage_diff_24m": str(leak_diff_path),
        "flux_residual_384m": str(flux_res_path),
    }
