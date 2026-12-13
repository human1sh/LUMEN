from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

from src.baselines import bicubic_upsample_ntl, index_weighted_disaggregation
from src.dataset import WaldScaleDataset
from src.model import DualBranchPhysicsUNet
from src.physics import PSFBlockForwardOperator


def _eval_30m_method(
    test_df: pd.DataFrame,
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    cfg: Dict[str, Any],
) -> Dict[str, float]:
    """
    Evaluate a 30 m super-resolution method across Pillars 1, 3, and 4 on the
    held-out spatially disjoint test split.
    """
    scale = int(cfg["grid"]["scale_factor"])
    psf_op = PSFBlockForwardOperator(scale=scale, psf_sigma=float(cfg["physics"]["psf_sigma_px"]))
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])
    ndvi_strict = float(cfg["physics"]["ndvi_veg_strict"])

    abs_err_blk = 0.0
    abs_err_psf = 0.0
    true_flux_sum = 0.0
    pred_flux_sum = 0.0

    water_sum, water_cnt = 0.0, 0
    veg_sum, veg_cnt = 0.0, 0
    veg_strict_sum, veg_strict_cnt = 0.0, 0
    built_sum, built_cnt = 0.0, 0
    nonbuilt_sum, nonbuilt_cnt = 0.0, 0

    top10_built_hits, top10_total = 0, 0
    auc_scores: List[float] = []

    for _, row in test_df.iterrows():
        data = np.load(row["path"])
        optical = data["optical"].astype(np.float32)  # (5, 256, 256)
        ntl_lr = data["ntl_lr"].astype(np.float32)    # (16, 16)
        valid = data["valid"].astype(bool)            # (256, 256)

        pred_hr = np.maximum(predict_fn(optical, ntl_lr).astype(np.float32), 0.0)

        # Pillar 1: Radiance Conservation
        pred_t = torch.from_numpy(pred_hr)[None, None]
        with torch.no_grad():
            pred_lr_blk = psf_op.exact_block_aggregate(pred_t, scale)[0, 0].numpy()
            pred_lr_psf = psf_op(pred_t)[0, 0].numpy()

        abs_err_blk += float(np.abs(pred_lr_blk - ntl_lr).sum())
        abs_err_psf += float(np.abs(pred_lr_psf - ntl_lr).sum())
        true_flux_sum += float(ntl_lr.sum())
        pred_flux_sum += float(pred_lr_blk.sum())

        # Pillar 3: Water & Vegetation Leakage
        ndvi = optical[3]
        ndwi = optical[4]
        m_water = valid & (ndwi > ndwi_thr)
        m_veg = valid & (ndvi > ndvi_thr) & (~m_water)
        m_veg_strict = valid & (ndvi > ndvi_strict) & (~m_water)
        m_built = valid & (ndvi < 0.25) & (ndwi <= ndwi_thr)
        m_nonbuilt = valid & ((ndvi > ndvi_thr) | (ndwi > ndwi_thr))

        if m_water.any():
            water_sum += float(pred_hr[m_water].sum())
            water_cnt += int(m_water.sum())
        if m_veg.any():
            veg_sum += float(pred_hr[m_veg].sum())
            veg_cnt += int(m_veg.sum())
        if m_veg_strict.any():
            veg_strict_sum += float(pred_hr[m_veg_strict].sum())
            veg_strict_cnt += int(m_veg_strict.sum())
        if m_built.any():
            built_sum += float(pred_hr[m_built].sum())
            built_cnt += int(m_built.sum())
        if m_nonbuilt.any():
            nonbuilt_sum += float(pred_hr[m_nonbuilt].sum())
            nonbuilt_cnt += int(m_nonbuilt.sum())

        # Pillar 4: Infrastructure Alignment on illuminated urban/peri-urban tiles
        if float(ntl_lr.mean()) >= 15.0:
            vals_v = pred_hr[valid]
            thr90 = np.percentile(vals_v, 90)
            m_top10 = valid & (pred_hr >= thr90) & (pred_hr > 0)
            if m_top10.any():
                m_infra = valid & (ndvi < 0.30) & (ndwi <= ndwi_thr)
                top10_built_hits += int((m_top10 & m_infra).sum())
                top10_total += int(m_top10.sum())
            # ROC-AUC separating built-up vs (water + dense veg)
            m_eval = m_built | m_nonbuilt
            if m_built.sum() >= 50 and m_nonbuilt.sum() >= 50:
                y_true = m_built[m_eval].astype(np.int32)
                y_score = pred_hr[m_eval]
                try:
                    auc_scores.append(float(roc_auc_score(y_true, y_score)))
                except ValueError:
                    pass

    eps = 1e-8
    mean_water = water_sum / max(water_cnt, 1)
    mean_veg = veg_sum / max(veg_cnt, 1)
    mean_veg_strict = veg_strict_sum / max(veg_strict_cnt, 1)
    mean_built = built_sum / max(built_cnt, 1)
    mean_nonbuilt = nonbuilt_sum / max(nonbuilt_cnt, 1)

    return {
        "flux_rel_l1_blk_pct": 100.0 * abs_err_blk / (true_flux_sum + eps),
        "flux_rel_l1_psf_pct": 100.0 * abs_err_psf / (true_flux_sum + eps),
        "flux_total_bias_pct": 100.0 * (pred_flux_sum - true_flux_sum) / (true_flux_sum + eps),
        "mean_ntl_water": mean_water,
        "mean_ntl_veg": mean_veg,
        "mean_ntl_veg_strict": mean_veg_strict,
        "mean_ntl_builtup": mean_built,
        "urban_contrast_ratio": mean_built / (mean_nonbuilt + eps),
        "top10_infra_precision_pct": 100.0 * top10_built_hits / max(top10_total, 1),
        "infra_vs_greenblue_auc": float(np.mean(auc_scores)) if auc_scores else float("nan"),
    }


def _eval_wald_method(
    wald_ds: WaldScaleDataset,
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Dict[str, float]:
    """
    Pillar 2: Wald's Protocol cross-scale validation (1.92 km -> 480 m, 4x)
    against true 480 m VIIRS NTL on held-out test macro-blocks.
    """
    se_sum, n_px = 0.0, 0.0
    log_se_sum = 0.0
    psnr_list, ssim_list = [], []

    for i in range(len(wald_ds)):
        sample = wald_ds[i]
        opt = sample["optical"].numpy()          # (5, 32, 32)
        ntl_lr = sample["ntl_lr"].numpy()[0]     # (8, 8)
        gt_hr = sample["ntl_hr_gt"].numpy()[0]   # (32, 32)
        valid = sample["valid"].numpy()[0] > 0.5

        pred = np.maximum(predict_fn(opt, ntl_lr).astype(np.float32), 0.0)

        diff = pred[valid] - gt_hr[valid]
        se_sum += float((diff ** 2).sum())
        log_se_sum += float(((np.log1p(pred[valid]) - np.log1p(gt_hr[valid])) ** 2).sum())
        n_px += float(valid.sum())

        # Per-patch PSNR & SSIM in log1p space and linear dynamic range
        dr = max(float(gt_hr.max()), 1.0)
        mse_patch = float(np.mean((pred - gt_hr) ** 2))
        psnr_patch = 10.0 * np.log10((dr ** 2) / max(mse_patch, 1e-8))
        psnr_list.append(psnr_patch)

        ssim_patch = float(ssim(gt_hr, pred, data_range=dr, win_size=7))
        ssim_list.append(ssim_patch)

    return {
        "wald_rmse": float(np.sqrt(se_sum / max(n_px, 1.0))),
        "wald_log_rmse": float(np.sqrt(log_se_sum / max(n_px, 1.0))),
        "wald_psnr_db": float(np.mean(psnr_list)) if psnr_list else float("nan"),
        "wald_ssim": float(np.mean(ssim_list)) if ssim_list else float("nan"),
        "wald_n_patches": len(wald_ds),
    }


def evaluate_all_methods(cfg: Dict[str, Any], include_model: bool = True) -> pd.DataFrame:
    """Run the 4-pillar benchmark for baselines and (optionally) trained Physics-Guided U-Net."""
    scale = int(cfg["grid"]["scale_factor"])
    degrade = int(cfg["wald"]["degrade_factor"])
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    df = pd.read_csv(cfg["paths"]["tile_index"])
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    wald_test_ds = WaldScaleDataset(
        cfg["paths"]["viirs_coarse"],
        cfg["paths"]["optical_coarse"],
        cfg["paths"]["split_map"],
        split="test",
        degrade_factor=degrade,
        tile_size_hr=int(cfg["wald"]["tile_size_hr"]),
        stride_hr=int(cfg["wald"]["stride_hr"]),
        augment=False,
    )

    methods_30m: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
        "Bicubic Upsampling": lambda opt, lr: bicubic_upsample_ntl(lr, scale=scale),
        "Optical-Index Disaggregation": lambda opt, lr: index_weighted_disaggregation(
            lr, opt, scale=scale, ndwi_thresh=ndwi_thr, ndvi_thresh=ndvi_thr
        ),
    }
    methods_wald: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
        "Bicubic Upsampling": lambda opt, lr: bicubic_upsample_ntl(lr, scale=degrade),
        "Optical-Index Disaggregation": lambda opt, lr: index_weighted_disaggregation(
            lr, opt, scale=degrade, ndwi_thresh=ndwi_thr, ndvi_thresh=ndvi_thr
        ),
    }

    if include_model:
        ckpt_30m = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
        ckpt_wald = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_wald_384m_best.pt"
        if ckpt_30m.exists():
            m30 = DualBranchPhysicsUNet(
                in_optical_ch=int(cfg["model"]["in_optical_ch"]),
                in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
                base_ch=int(cfg["model"]["base_channels"]),
                scale=scale,
            )
            m30.load_state_dict(torch.load(ckpt_30m, map_location="cpu")["model_state_dict"])
            m30.eval()

            def _pred_30m(opt: np.ndarray, lr: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    o_t = torch.from_numpy(opt)[None]
                    l_t = torch.from_numpy(lr)[None, None]
                    return m30(o_t, l_t)[0, 0].numpy()

            methods_30m["Physics-Guided Dual-Branch U-Net"] = _pred_30m

        if ckpt_wald.exists():
            mw = DualBranchPhysicsUNet(
                in_optical_ch=int(cfg["model"]["in_optical_ch"]),
                in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
                base_ch=int(cfg["model"]["base_channels"]),
                scale=degrade,
            )
            mw.load_state_dict(torch.load(ckpt_wald, map_location="cpu")["model_state_dict"])
            mw.eval()

            def _pred_wald(opt: np.ndarray, lr: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    o_t = torch.from_numpy(opt)[None]
                    l_t = torch.from_numpy(lr)[None, None]
                    return mw(o_t, l_t)[0, 0].numpy()

            methods_wald["Physics-Guided Dual-Branch U-Net"] = _pred_wald

    rows = []
    for name, fn30 in methods_30m.items():
        print(f"Evaluating [{name}] on {len(test_df)} test tiles (30m) + {len(wald_test_ds)} Wald patches (480m)...")
        m30_res = _eval_30m_method(test_df, fn30, cfg)
        mw_res = _eval_wald_method(wald_test_ds, methods_wald[name]) if name in methods_wald else {}
        rec = {"method": name, **m30_res, **mw_res}
        rows.append(rec)

    res_df = pd.DataFrame(rows)

    # Compute % leakage reduction relative to Bicubic baseline
    bic_row = res_df[res_df["method"] == "Bicubic Upsampling"].iloc[0]
    res_df["water_leakage_reduction_pct"] = 100.0 * (
        1.0 - res_df["mean_ntl_water"] / max(bic_row["mean_ntl_water"], 1e-8)
    )
    res_df["veg_leakage_reduction_pct"] = 100.0 * (
        1.0 - res_df["mean_ntl_veg"] / max(bic_row["mean_ntl_veg"], 1e-8)
    )
    res_df["veg_strict_reduction_pct"] = 100.0 * (
        1.0 - res_df["mean_ntl_veg_strict"] / max(bic_row["mean_ntl_veg_strict"], 1e-8)
    )

    out_dir = Path(cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "full" if include_model else "baselines"
    res_df.to_csv(out_dir / f"metrics_{suffix}.csv", index=False)
    with open(out_dir / f"metrics_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(res_df.to_dict(orient="records"), f, indent=2)

    return res_df
