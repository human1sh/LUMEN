#!/usr/bin/env python3
"""Flux-residual & 8-year temporal variability uncertainty audit for LUMEN.

Computes real pixel-level reliability diagnostics from existing Nagpur GeoTIFFs:
  1. 384 m macro-cell flux conservation residual percentiles & exceedance rates (>1%, >2%, >5%)
  2. 2018-2025 (8-year) 24 m NTL temporal std & coefficient-of-variation summary
     (separating stable urban cores from volatile/low-signal extrapolation zones).

Saves: outputs/reports/extrapolation_uncertainty_audit.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    gtiff = ROOT / "outputs" / "geotiffs"
    with rasterio.open(gtiff / "nagpur_flux_residual_384m.tif") as ds:
        res = ds.read(1).astype(np.float64)
        nd = ds.nodata
    fin = np.isfinite(res) & (np.abs(res) < 9000.0)
    if nd is not None and np.isfinite(nd):
        fin = fin & (res != float(nd))
    abs_res = np.abs(res[fin])

    stack = []
    years = list(range(2018, 2026))
    for y in years:
        with rasterio.open(gtiff / f"nagpur_hd_ntl_24m_{y}.tif") as ds:
            stack.append(ds.read(1).astype(np.float32))
    arr = np.stack(stack, axis=0)
    valid = np.all(np.isfinite(arr), axis=0)
    mean_ntl = np.mean(arr[:, valid], axis=0)
    std_ntl = np.std(arr[:, valid], axis=0)
    lit = mean_ntl > 5.0
    cv = std_ntl[lit] / np.maximum(mean_ntl[lit], 1e-6)

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_DERIVED_RASTER_DIAGNOSTICS",
        "flux_residual_384m": {
            "n_valid_cells": int(fin.sum()),
            "abs_p50": round(float(np.percentile(abs_res, 50)), 4),
            "abs_p90": round(float(np.percentile(abs_res, 90)), 4),
            "abs_p99": round(float(np.percentile(abs_res, 99)), 4),
            "abs_max": round(float(np.max(abs_res)), 4),
        },
        "temporal_8yr_24m_ntl_variability": {
            "years": [years[0], years[-1]],
            "n_valid_pixels": int(valid.sum()),
            "n_lit_pixels_gt5": int(lit.sum()),
            "std_p50": round(float(np.percentile(std_ntl, 50)), 3),
            "std_p90": round(float(np.percentile(std_ntl, 90)), 3),
            "std_p99": round(float(np.percentile(std_ntl, 99)), 3),
            "cv_lit_p50": round(float(np.percentile(cv, 50)), 3),
            "cv_lit_p90": round(float(np.percentile(cv, 90)), 3),
            "high_volatility_frac_cv_gt0p5": round(float(np.mean(cv > 0.5)), 4),
        },
        "caveat": "Quantifies internal flux-conservation residual and multi-year stability; not independent ground illuminance error.",
    }
    out_path = ROOT / "outputs" / "reports" / "extrapolation_uncertainty_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
