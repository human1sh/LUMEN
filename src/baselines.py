from __future__ import annotations

from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F


def bicubic_upsample_ntl(ntl_lr: np.ndarray, scale: int) -> np.ndarray:
    """
    Baseline 1: Bicubic upsampling of coarse VIIRS NTL to high resolution,
    clamped to non-negative radiance.
    """
    t = torch.from_numpy(ntl_lr.astype(np.float32))[None, None, :, :]
    up = F.interpolate(t, scale_factor=scale, mode="bicubic", align_corners=False)
    return torch.clamp(up, min=0.0)[0, 0].numpy()


def compute_builtup_weight(
    optical: np.ndarray,
    ndwi_thresh: float = 0.0,
    ndvi_thresh: float = 0.45,
) -> np.ndarray:
    """
    Compute a smooth, physically grounded non-water / non-vegetation built-up
    allocation weight from 5-channel optical input [B3, B4, B5, NDVI, NDWI].
    """
    b3 = optical[0].astype(np.float32)
    b4 = optical[1].astype(np.float32)
    ndvi = optical[3].astype(np.float32)
    ndwi = optical[4].astype(np.float32)

    # Smooth suppression of water (NDWI > 0) and dense vegetation (NDVI > 0.45)
    w_water = 1.0 / (1.0 + np.exp(np.clip(30.0 * (ndwi - ndwi_thresh), -20.0, 20.0)))
    w_veg = 1.0 / (1.0 + np.exp(np.clip(10.0 * (ndvi - ndvi_thresh), -20.0, 20.0)))

    # Visible albedo cue: impervious concrete/asphalt/roofs vs dark shadows
    vis_albedo = np.clip((b3 + b4) / 0.22, 0.2, 1.8)

    weight = 1e-4 + (w_water * w_veg * vis_albedo)
    return weight.astype(np.float32)


def index_weighted_disaggregation(
    ntl_lr: np.ndarray,
    optical: np.ndarray,
    scale: int,
    ndwi_thresh: float = 0.0,
    ndvi_thresh: float = 0.45,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Baseline 2: Classical optical-index weighted dasymetric disaggregation.
    Redistributes each coarse NTL pixel across its (scale x scale) HR block
    proportional to the built-up weight, guaranteeing exact block flux conservation.
    """
    h_lr, w_lr = ntl_lr.shape
    weight = compute_builtup_weight(optical, ndwi_thresh=ndwi_thresh, ndvi_thresh=ndvi_thresh)
    weight = weight[: h_lr * scale, : w_lr * scale]

    w_blocks = weight.reshape(h_lr, scale, w_lr, scale)
    block_mean = w_blocks.mean(axis=(1, 3), keepdims=True)
    norm_w = w_blocks / (block_mean + eps)

    ntl_hr = (ntl_lr[:, None, :, None].astype(np.float32) * norm_w).reshape(h_lr * scale, w_lr * scale)
    return np.maximum(ntl_hr, 0.0).astype(np.float32)


def index_weighted_disaggregation_torch(
    ntl_lr: torch.Tensor,
    optical: torch.Tensor,
    scale: int,
    ndwi_thresh: float = 0.0,
    ndvi_thresh: float = 0.45,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Torch batched version of Baseline 2 for fast prior computation during training."""
    b3 = optical[:, 0:1]
    b4 = optical[:, 1:2]
    ndvi = optical[:, 3:4]
    ndwi = optical[:, 4:5]

    w_water = torch.sigmoid(-30.0 * (ndwi - ndwi_thresh))
    w_veg = torch.sigmoid(-10.0 * (ndvi - ndvi_thresh))
    vis_albedo = torch.clamp((b3 + b4) / 0.22, 0.2, 1.8)
    weight = 1e-4 + w_water * w_veg * vis_albedo

    block_mean = F.avg_pool2d(weight, kernel_size=scale, stride=scale)
    block_mean_up = F.interpolate(block_mean, scale_factor=scale, mode="nearest")
    ntl_up = F.interpolate(ntl_lr, scale_factor=scale, mode="nearest")
    return torch.clamp(ntl_up * (weight / (block_mean_up + eps)), min=0.0)
