#!/usr/bin/env python3
"""Exploratory Data Analysis (EDA) for VIIRS Black Marble NTL & Landsat-9 SR inputs."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.preprocessing import compute_spectral_indices, scale_landsat_sr


def run_eda(cfg: dict) -> None:
    paths = cfg["paths"]

    print("=== 1. RASTER METADATA ===")
    for name, key in [
        ("VIIRS", "viirs_raw"),
        ("Green (BAND2)", "optical_green_raw"),
        ("Red (BAND3)", "optical_red_raw"),
        ("NIR (BAND4)", "optical_nir_raw"),
        ("SWIR (BAND5)", "optical_swir_raw"),
    ]:
        p = paths[key]
        with rasterio.open(p) as src:
            wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            print(f"\n[{name}] {os.path.basename(p)}")
            print(f"  CRS: {src.crs} | Shape: {src.height}x{src.width} | Dtype: {src.dtypes[0]} | Nodata: {src.nodata}")
            print(f"  Res: {src.res} | WGS84: lon=[{wgs[0]:.4f}, {wgs[2]:.4f}], lat=[{wgs[1]:.4f}, {wgs[3]:.4f}]")

    print("\n=== 2. ISRO LISS-3 BOA ALIGNMENT & REFLECTANCE (2x SUBSAMPLED) ===")
    with (
        rasterio.open(paths["optical_green_raw"]) as s3,
        rasterio.open(paths["optical_red_raw"]) as s4,
        rasterio.open(paths["optical_nir_raw"]) as s5,
        rasterio.open(paths["optical_swir_raw"]) as sw,
    ):
        print(
            f"  Same CRS: {s3.crs == s4.crs == s5.crs == sw.crs} | "
            f"Same Shape: {s3.shape == s4.shape == s5.shape == sw.shape} | "
            f"Same Transform: {s3.transform == s4.transform == s5.transform == sw.transform}"
        )
        l9_wgs = transform_bounds(s3.crs, "EPSG:4326", *s3.bounds)
        d3, d4, d5, dsw = s3.read(1)[::2, ::2], s4.read(1)[::2, ::2], s5.read(1)[::2, ::2], sw.read(1)[::2, ::2]

    valid = (d3 > 0) & (d3 < 65535) & (d4 > 0) & (d4 < 65535) & (d5 > 0) & (d5 < 65535) & (dsw > 0) & (dsw < 65535)
    print(f"  Valid pixel coverage: {100.0 * valid.mean():.2f}%")

    from src.bhoonidhi import scale_isro_optical_sr
    b3 = scale_isro_optical_sr(d3[valid])
    b4 = scale_isro_optical_sr(d4[valid])
    b5 = scale_isro_optical_sr(d5[valid])
    bsw = scale_isro_optical_sr(dsw[valid])
    ndvi, mndwi = compute_spectral_indices(b3, b4, b5, swir=bsw)
    qs = [1, 5, 25, 50, 75, 95, 99]
    print(f"  NDVI  quantiles {qs}: {np.round(np.percentile(ndvi, qs), 4)}")
    print(f"  MNDWI quantiles {qs}: {np.round(np.percentile(mndwi, qs), 4)}")
    print(f"  Water (MNDWI > 0.0): {100.0 * (mndwi > 0.0).mean():.2f}% | Dense Veg (NDVI > 0.45): {100.0 * (ndvi > 0.45).mean():.2f}%")

    print("\n=== 3. VIIRS NTL OVER LANDSAT-9 FOOTPRINT ===")
    with rasterio.open(paths["viirs_raw"]) as vsrc:
        win = from_bounds(l9_wgs[0] - 0.05, l9_wgs[1] - 0.05, l9_wgs[2] + 0.05, l9_wgs[3] + 0.05, vsrc.transform)
        win = win.round_offsets().round_lengths()
        vcrop = vsrc.read(1, window=win)
        lat_mid = 0.5 * (l9_wgs[1] + l9_wgs[3])
        mx = vsrc.res[0] * 111320.0 * np.cos(np.deg2rad(lat_mid))
        my = vsrc.res[1] * 111320.0
        print(f"  Crop shape: {vcrop.shape} | Native pixel @ {lat_mid:.2f}N: {mx:.1f}m (E-W) x {my:.1f}m (N-S)")
        vqs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
        print(f"  VIIRS quantiles {vqs}: {np.percentile(vcrop, vqs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw VIIRS NTL and Landsat-9 GeoTIFFs.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    run_eda(load_config(args.config))


if __name__ == "__main__":
    main()
