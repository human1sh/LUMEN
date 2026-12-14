from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines import index_weighted_disaggregation_torch


def make_gaussian_kernel2d(sigma: float, kernel_size: int | None = None) -> torch.Tensor:
    """Create a normalized 2D Gaussian PSF kernel as a (1, 1, K, K) float32 tensor."""
    if sigma <= 0:
        return torch.ones((1, 1, 1, 1), dtype=torch.float32)
    if kernel_size is None:
        radius = max(1, int(round(3.0 * sigma)))
        kernel_size = 2 * radius + 1
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    return g2d.view(1, 1, kernel_size, kernel_size)


class PSFBlockForwardOperator(nn.Module):
    """
    Differentiable forward sensor operator mapping 30 m HD-NTL predictions
    back to the coarse VIIRS grid:
        I_LR_hat = AvgPool_s( PSF_sigma * I_HR_hat )
    """

    def __init__(self, scale: int = 16, psf_sigma: float = 1.5) -> None:
        super().__init__()
        self.scale = scale
        self.psf_sigma = psf_sigma
        kernel = make_gaussian_kernel2d(psf_sigma)
        self.pad = kernel.shape[-1] // 2
        self.register_buffer("psf_kernel", kernel)

    def forward(self, x_hr: torch.Tensor) -> torch.Tensor:
        if self.psf_sigma > 0 and self.pad > 0:
            x_blur = F.conv2d(F.pad(x_hr, (self.pad, self.pad, self.pad, self.pad), mode="reflect"), self.psf_kernel)
        else:
            x_blur = x_hr
        return F.avg_pool2d(x_blur, kernel_size=self.scale, stride=self.scale)

    @staticmethod
    def exact_block_aggregate(x_hr: torch.Tensor, scale: int) -> torch.Tensor:
        """Exact area-preserving block aggregation without PSF blur."""
        return F.avg_pool2d(x_hr, kernel_size=scale, stride=scale)


class PhysicsGuidedNTLLoss(nn.Module):
    """
    Composite physics-informed loss for multi-modal NTL super-resolution:
      1. Radiance conservation (PSF forward operator + exact block aggregation)
      2. Water body suppression (NDWI > threshold)
      3. Dense vegetation / park suppression (NDVI > threshold)
      4. Optical edge-aware spatial smoothness (TV weighted by optical gradients)
      5. Mild structural prior alignment (index-weighted disaggregation in log1p space)
    """

    def __init__(
        self,
        scale: int = 16,
        psf_sigma: float = 1.5,
        ndwi_thresh: float = 0.0,
        ndvi_thresh: float = 0.45,
        w_flux: float = 10.0,
        w_water: float = 4.0,
        w_veg: float = 2.0,
        w_tv_edge: float = 0.15,
        w_prior: float = 0.25,
        w_tail_imbalance: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.ndwi_thresh = ndwi_thresh
        self.ndvi_thresh = ndvi_thresh
        self.w_flux = w_flux
        self.w_water = w_water
        self.w_veg = w_veg
        self.w_tv_edge = w_tv_edge
        self.w_prior = w_prior
        self.w_tail_imbalance = w_tail_imbalance
        self.forward_op = PSFBlockForwardOperator(scale=scale, psf_sigma=psf_sigma)

    def forward(
        self,
        pred_hr: torch.Tensor,
        ntl_lr: torch.Tensor,
        optical: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        eps = 1e-6
        if valid_mask is None:
            valid_mask = torch.ones_like(pred_hr)

        # 1. Radiance conservation (both PSF-blurred forward operator and exact block mean)
        pred_lr_psf = self.forward_op(pred_hr)
        pred_lr_blk = self.forward_op.exact_block_aggregate(pred_hr, self.scale)

        rel_l1_psf = (pred_lr_psf - ntl_lr).abs().sum() / (ntl_lr.abs().sum() + eps)
        rel_l1_blk = (pred_lr_blk - ntl_lr).abs().sum() / (ntl_lr.abs().sum() + eps)
        log_l1_psf = F.smooth_l1_loss(torch.log1p(pred_lr_psf), torch.log1p(ntl_lr))
        loss_flux = 0.5 * rel_l1_psf + 0.5 * rel_l1_blk + log_l1_psf

        # 2. Water suppression (linear normalized energy — convex, prevents Jensen spike collapse)
        ndwi = optical[:, 4:5]
        water_prob = torch.sigmoid(25.0 * (ndwi - self.ndwi_thresh)) * valid_mask
        ntl_scale = ntl_lr.mean().detach() + 1.0
        water_denom = water_prob.sum() + 1.0
        loss_water = (water_prob * (pred_hr / ntl_scale)).sum() / water_denom

        # 3. Vegetation suppression (linear normalized energy above NDVI > 0.45)
        ndvi = optical[:, 3:4]
        veg_prob = torch.sigmoid(12.0 * (ndvi - self.ndvi_thresh)) * valid_mask
        veg_denom = veg_prob.sum() + 1.0
        loss_veg = (veg_prob * (pred_hr / ntl_scale)).sum() / veg_denom

        # 4. Edge-aware TV smoothness guided by optical gradients (B3, B4, B5, NDVI)
        log_pred = torch.log1p(pred_hr)
        opt_guide = optical[:, :4]
        gx_opt = (opt_guide[:, :, :, 1:] - opt_guide[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        gy_opt = (opt_guide[:, :, 1:, :] - opt_guide[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        wx = torch.exp(-12.0 * gx_opt)
        wy = torch.exp(-12.0 * gy_opt)
        gx_pred = (log_pred[:, :, :, 1:] - log_pred[:, :, :, :-1]).abs()
        gy_pred = (log_pred[:, :, 1:, :] - log_pred[:, :, :-1, :]).abs()
        loss_tv = (wx * gx_pred).mean() + (wy * gy_pred).mean()

        # 5. Built-up structural prior alignment (anchors urban cores & roads smoothly)
        if self.w_prior > 0 or self.w_tail_imbalance > 0:
            with torch.no_grad():
                prior_hr = index_weighted_disaggregation_torch(
                    ntl_lr, optical, self.scale, self.ndwi_thresh, self.ndvi_thresh
                )
        if self.w_prior > 0:
            loss_prior = F.smooth_l1_loss(log_pred * valid_mask, torch.log1p(prior_hr) * valid_mask)
        else:
            loss_prior = torch.tensor(0.0, device=pred_hr.device)

        # 6. Imbalanced EO tail loss: upweight rare bright arterial hubs & dim built-up pockets
        if self.w_tail_imbalance > 0:
            with torch.no_grad():
                lr_q75 = torch.quantile(ntl_lr.flatten(), 0.75)
                tail_lr_w = 1.0 + 2.0 * (ntl_lr > lr_q75).float()
                built_tail = valid_mask * ((ndvi < 0.25) & (ndwi <= self.ndwi_thresh)).float()
                # Focus on urban dark/moderate pockets vs rare bright arterial corridors
                hr_tail_w = 1.0 + 2.0 * built_tail
            lr_err = F.smooth_l1_loss(torch.log1p(pred_lr_blk), torch.log1p(ntl_lr), reduction="none")
            hr_err = F.smooth_l1_loss(log_pred * valid_mask, torch.log1p(prior_hr) * valid_mask, reduction="none")
            loss_tail = 0.6 * (tail_lr_w * lr_err).mean() + 0.4 * (hr_tail_w * hr_err).mean()
        else:
            loss_tail = torch.tensor(0.0, device=pred_hr.device)

        total = (
            self.w_flux * loss_flux
            + self.w_water * loss_water
            + self.w_veg * loss_veg
            + self.w_tv_edge * loss_tv
            + self.w_prior * loss_prior
            + self.w_tail_imbalance * loss_tail
        )
        metrics = {
            "loss_total": float(total.item()),
            "loss_flux": float(loss_flux.item()),
            "rel_flux_blk": float(rel_l1_blk.item()),
            "loss_water": float(loss_water.item()),
            "loss_veg": float(loss_veg.item()),
            "loss_tv": float(loss_tv.item()),
            "loss_prior": float(loss_prior.item()),
            "loss_tail": float(loss_tail.item()),
        }
        return total, metrics
