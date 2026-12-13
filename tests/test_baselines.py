from __future__ import annotations

import numpy as np
import torch

from src.baselines import (
    bicubic_upsample_ntl,
    index_weighted_disaggregation,
    index_weighted_disaggregation_torch,
)


def _synthetic_tile(scale: int = 16):
    h_lr, w_lr = 4, 4
    h_hr, w_hr = h_lr * scale, w_lr * scale
    rng = np.random.default_rng(0)
    ntl_lr = rng.uniform(10.0, 200.0, size=(h_lr, w_lr)).astype(np.float32)

    # Mixed coarse blocks: left half of each block is built-up, right half is veg/water
    opt = np.zeros((5, h_hr, w_hr), dtype=np.float32)
    opt[0] = 0.12  # B3
    opt[1] = 0.12  # B4
    opt[2] = 0.18  # B5
    col_in_blk = np.arange(w_hr) % scale
    is_built = col_in_blk < (scale // 2)
    opt[3, :, is_built] = 0.15    # built-up NDVI
    opt[3, :, ~is_built] = 0.65   # dense vegetation NDVI
    opt[4, :, is_built] = -0.25   # land NDWI
    opt[4, :, ~is_built] = 0.25   # water NDWI
    return opt, ntl_lr


def test_bicubic_upsample_shape_and_nonnegativity() -> None:
    _, ntl_lr = _synthetic_tile(scale=16)
    up = bicubic_upsample_ntl(ntl_lr, scale=16)
    assert up.shape == (64, 64)
    assert float(up.min()) >= 0.0


def test_index_disaggregation_exact_flux_and_suppression() -> None:
    scale = 16
    opt, ntl_lr = _synthetic_tile(scale=scale)
    pred_hr = index_weighted_disaggregation(ntl_lr, opt, scale=scale)
    assert pred_hr.shape == (64, 64)
    assert float(pred_hr.min()) >= 0.0

    # Verify exact per-block radiance conservation
    reagg = pred_hr.reshape(4, scale, 4, scale).mean(axis=(1, 3))
    rel_err = np.abs(reagg - ntl_lr).sum() / ntl_lr.sum()
    assert rel_err < 1e-4

    # Verify water and dense vegetation receive much less radiance than built-up
    water_mean = pred_hr[opt[4] > 0.0].mean()
    built_mean = pred_hr[(opt[3] < 0.25) & (opt[4] <= 0.0)].mean()
    assert water_mean < 0.1 * built_mean


def test_index_disaggregation_torch_matches_numpy() -> None:
    scale = 8
    opt, ntl_lr = _synthetic_tile(scale=scale)
    np_out = index_weighted_disaggregation(ntl_lr, opt, scale=scale)
    th_out = index_weighted_disaggregation_torch(
        torch.from_numpy(ntl_lr)[None, None],
        torch.from_numpy(opt)[None],
        scale=scale,
    )[0, 0].numpy()
    assert np.allclose(np_out, th_out, rtol=1e-4, atol=1e-4)
