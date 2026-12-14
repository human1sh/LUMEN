from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.transform import Affine

from src.road_isolation import (
    compute_sar_road_likelihood,
    isolate_roadway_illumination,
    lee_speckle_filter,
    verify_against_infrastructure_gt,
)


def test_sar_speckle_and_road_likelihood() -> None:
    rng = np.random.default_rng(7)
    # Smooth flat road (low backscatter = 0.05) vs bright building (double-bounce = 0.80)
    sar_lin = np.full((32, 32), 0.80, dtype=np.float32)
    sar_lin[12:20, :] = 0.05
    sar_noisy = sar_lin * rng.uniform(0.85, 1.15, size=sar_lin.shape).astype(np.float32)

    filtered = lee_speckle_filter(sar_noisy, window=3)
    assert filtered[12:20, :].mean() < filtered[:10, :].mean()

    sar_db = 10.0 * np.log10(np.maximum(filtered, 1e-6))
    ndvi = np.full((32, 32), 0.10, dtype=np.float32)
    mndwi = np.full((32, 32), -0.20, dtype=np.float32)
    valid = np.ones((32, 32), dtype=bool)

    prob = compute_sar_road_likelihood(sar_db, ndvi, mndwi, valid)
    assert prob[12:20, :].mean() > 0.75
    assert prob[:10, :].mean() < 0.25


def test_roadway_isolation_conserves_flux_and_verifies_poles(tmp_path: Path) -> None:
    hd_ntl = np.full((32, 32), 40.0, dtype=np.float32)
    hd_ntl[12:18, :] = 120.0
    hd_ntl[:4, :] = 2.0  # park/water strip

    road_mask = np.zeros((32, 32), dtype=bool)
    road_mask[12:18, :] = True
    ndvi = np.full((32, 32), 0.12, dtype=np.float32)
    ndvi[:4, :] = 0.65
    mndwi = np.full((32, 32), -0.2, dtype=np.float32)
    valid = np.ones((32, 32), dtype=bool)

    sar_prob = np.where(road_mask, 0.9, 0.1).astype(np.float32)
    res = isolate_roadway_illumination(hd_ntl, road_mask, ndvi, mndwi, valid, sar_road_prob=sar_prob, scale=16)

    # Exact coarse-block radiance conservation
    orig_blk = hd_ntl.reshape(2, 16, 2, 16).mean(axis=(1, 3))
    new_blk = res["hd_ntl_refined"].reshape(2, 16, 2, 16).mean(axis=(1, 3))
    assert np.allclose(orig_blk, new_blk, atol=1e-3)
    assert res["road_mean_ntl"] > res["rooftop_mean_ntl"]

    # Ground-truth pole CSV verification
    tf = Affine.translation(300000.0, 2340000.0) * Affine.scale(24.0, -24.0)
    poles_csv = tmp_path / "poles.csv"
    pd.DataFrame(
        {
            "lat": [21.150, 21.151, 21.152, 21.153],
            "lon": [79.080, 79.081, 79.082, 79.083],
            "lux": [30.0, 32.0, 35.0, 28.0],
        }
    ).to_csv(poles_csv, index=False)

    gt = verify_against_infrastructure_gt(
        res["hd_ntl_refined"],
        res["road_valid"],
        res["non_emit"],
        tf,
        "EPSG:32644",
        poles_csv=poles_csv,
        lit_thresh=16.48,
    )
    assert gt["road_to_greenwater_contrast"] > 10.0
    assert gt["poles_gt_evaluated"] is True
