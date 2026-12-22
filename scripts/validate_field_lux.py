#!/usr/bin/env python3
"""Pre-registered municipal field-lux validation script for LUMEN.

Usage (once field CSV is delivered with pre-selected audit points):
    python3 scripts/validate_field_lux.py --lux-csv data/field_lux.csv --pred-tif outputs/geotiffs/nagpur_ntl_4p8m.tif

Expected CSV columns: lat, lon, measured_lux (optional: pole_status, notes)
Outputs Spearman rank correlation (with 1000x bootstrap 95% CI) between predicted
radiance and ground illuminance. Note: orbital radiance and ground lux are not in
the same physical units; rank correlation tests spatial prioritization validity only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float | list[float]]:
    from scipy.stats import spearmanr

    rho, pval = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(x)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = spearmanr(x[idx], y[idx]).statistic
    lo, hi = np.percentile(boots[~np.isnan(boots)], [2.5, 97.5])
    return {
        "n_points": int(n),
        "spearman_rho": round(float(rho), 4),
        "p_value": float(pval),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate LUMEN predictions against pre-registered municipal lux readings.")
    ap.add_argument("--lux-csv", type=Path, required=False)
    ap.add_argument("--pred-tif", type=Path, required=False)
    ap.add_argument("--synthetic-demo", action="store_true", help="Run a randomized synthetic smoke test (NOT real validation).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=Path("outputs/reports/field_lux_validation.json"))
    args = ap.parse_args()

    if args.synthetic_demo:
        rng = np.random.default_rng(args.seed)
        n = 30
        preds = rng.uniform(5.0, 120.0, n)
        lux_arr = np.clip(0.35 * preds + rng.normal(0.0, 8.0, n), 0.0, None)
        valid = np.ones(n, dtype=bool)
        data_mode = "SYNTHETIC_SMOKE_TEST_NOT_REAL_VALIDATION"
        csv_label, tif_label = f"synthetic_seed_{args.seed}", "synthetic_ntl_raster"
    else:
        if args.lux_csv is None or args.pred_tif is None:
            ap.error("--lux-csv and --pred-tif are required unless --synthetic-demo is set.")
        import rasterio

        rows = []
        with args.lux_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append((float(r["lat"]), float(r["lon"]), float(r["measured_lux"])))
        if len(rows) < 10:
            raise ValueError(f"Need at least 10 pre-registered points for rank validation, got {len(rows)}.")

        lats, lons, lux = zip(*rows)
        with rasterio.open(args.pred_tif) as ds:
            from rasterio.warp import transform

            xs, ys = transform("EPSG:4326", ds.crs, lons, lats)
            preds = np.array([float(v[0]) for v in ds.sample(zip(xs, ys))], dtype=np.float64)

        lux_arr = np.asarray(lux, dtype=np.float64)
        valid = np.isfinite(preds) & np.isfinite(lux_arr)
        data_mode = "REAL_FIELD_LUX"
        csv_label, tif_label = str(args.lux_csv), str(args.pred_tif)

    stats = _spearman_ci(preds[valid], lux_arr[valid])
    payload = {
        "data_mode": data_mode,
        "protocol": "pre_registered_rank_correlation",
        "lux_csv": csv_label,
        "pred_tif": tif_label,
        "valid_points": int(valid.sum()),
        "metrics": stats,
        "caveat": "Evaluates spatial prioritization (rank correlation) only; orbital radiance (nW/cm^2/sr) and ground lux are distinct physical quantities.",
    }
    if not args.synthetic_demo:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
