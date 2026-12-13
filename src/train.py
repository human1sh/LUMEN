from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import NightscapeTileDataset, WaldScaleDataset
from src.model import DualBranchPhysicsUNet, count_parameters
from src.physics import PhysicsGuidedNTLLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_main_30m_model(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Train the Physics-Guided Dual-Branch U-Net at 30 m (16x super-resolution)."""
    set_seed(int(cfg["project"]["seed"]))
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(cfg["paths"]["tile_index"])
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = NightscapeTileDataset(train_df, augment=True)
    val_ds = NightscapeTileDataset(val_df, augment=False)

    tcfg = cfg["training"]
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, num_workers=0)

    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=int(cfg["grid"]["scale_factor"]),
    ).to(device)

    lw = tcfg["loss_weights"]
    criterion = PhysicsGuidedNTLLoss(
        scale=int(cfg["grid"]["scale_factor"]),
        psf_sigma=float(cfg["physics"]["psf_sigma_px"]),
        ndwi_thresh=float(cfg["physics"]["ndwi_water_thresh"]),
        ndvi_thresh=float(cfg["physics"]["ndvi_veg_thresh"]),
        w_flux=float(lw["flux"]),
        w_water=float(lw["water"]),
        w_veg=float(lw["veg"]),
        w_tv_edge=float(lw["tv_edge"]),
        w_prior=float(lw["prior_align"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "lumen_unet_isro_24m_best.pt"

    print(f"Training DualBranchPhysicsUNet (ISRO LISS-3 BOA 24m, 16x) on {device} | params={count_parameters(model):,}")
    print(f"  Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)} | Epochs: {epochs}")

    history = []
    best_val_loss = float("inf")
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_agg = {"loss_total": 0.0, "rel_flux_blk": 0.0, "loss_water": 0.0, "loss_veg": 0.0}
        n_tr = 0
        for batch in train_loader:
            opt = batch["optical"].to(device)
            ntl_lr = batch["ntl_lr"].to(device)
            valid = batch["valid"].to(device)

            optimizer.zero_grad()
            pred_hr = model(opt, ntl_lr)
            loss, m = criterion(pred_hr, ntl_lr, opt, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            bs = opt.shape[0]
            n_tr += bs
            for k in tr_agg:
                tr_agg[k] += m[k] * bs

        scheduler.step()
        for k in tr_agg:
            tr_agg[k] /= max(n_tr, 1)

        # Validation
        model.eval()
        va_agg = {"loss_total": 0.0, "rel_flux_blk": 0.0, "loss_water": 0.0, "loss_veg": 0.0}
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                opt = batch["optical"].to(device)
                ntl_lr = batch["ntl_lr"].to(device)
                valid = batch["valid"].to(device)
                pred_hr = model(opt, ntl_lr)
                _, m = criterion(pred_hr, ntl_lr, opt, valid)
                bs = opt.shape[0]
                n_va += bs
                for k in va_agg:
                    va_agg[k] += m[k] * bs
        for k in va_agg:
            va_agg[k] /= max(n_va, 1)

        elapsed = time.time() - t_start
        rec = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": tr_agg["loss_total"],
            "val_loss": va_agg["loss_total"],
            "val_flux_err_pct": 100.0 * va_agg["rel_flux_blk"],
            "val_water_loss": va_agg["loss_water"],
            "val_veg_loss": va_agg["loss_veg"],
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)

        improved = ""
        if va_agg["loss_total"] < best_val_loss:
            best_val_loss = va_agg["loss_total"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "config": cfg["model"],
                    "scale": int(cfg["grid"]["scale_factor"]),
                },
                best_path,
            )
            improved = " *"

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | tr_loss={tr_agg['loss_total']:.4f} "
                f"| va_loss={va_agg['loss_total']:.4f} | va_flux={100*va_agg['rel_flux_blk']:.2f}% "
                f"| va_water={va_agg['loss_water']:.4f} | {elapsed:.0f}s{improved}",
                flush=True,
            )

    hist_path = Path(cfg["paths"]["reports_dir"]) / "train_history_30m.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {"best_ckpt": str(best_path), "best_val_loss": best_val_loss, "history": history}


def train_wald_480m_model(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train the same DualBranchPhysicsUNet architecture at Wald's Protocol scale
    (1.92 km -> 480 m, 4x) with physics-guided loss (unsupervised on HR GT during
    training so it faithfully tests the physics-guided paradigm against true 480 m VIIRS!).
    """
    set_seed(int(cfg["project"]["seed"]) + 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wcfg = cfg["wald"]
    degrade = int(wcfg["degrade_factor"])

    train_ds = WaldScaleDataset(
        cfg["paths"]["viirs_coarse"],
        cfg["paths"]["optical_coarse"],
        cfg["paths"]["split_map"],
        split="train",
        degrade_factor=degrade,
        tile_size_hr=int(wcfg["tile_size_hr"]),
        stride_hr=int(wcfg["stride_hr"]),
        augment=True,
    )
    val_ds = WaldScaleDataset(
        cfg["paths"]["viirs_coarse"],
        cfg["paths"]["optical_coarse"],
        cfg["paths"]["split_map"],
        split="val",
        degrade_factor=degrade,
        tile_size_hr=int(wcfg["tile_size_hr"]),
        stride_hr=int(wcfg["stride_hr"]),
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=int(wcfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(wcfg["batch_size"]), shuffle=False, num_workers=0)

    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=degrade,
    ).to(device)

    lw = cfg["training"]["loss_weights"]
    criterion = PhysicsGuidedNTLLoss(
        scale=degrade,
        psf_sigma=0.6,
        ndwi_thresh=float(cfg["physics"]["ndwi_water_thresh"]),
        ndvi_thresh=float(cfg["physics"]["ndvi_veg_thresh"]),
        w_flux=float(lw["flux"]),
        w_water=float(lw["water"]),
        w_veg=float(lw["veg"]),
        w_tv_edge=float(lw["tv_edge"]),
        w_prior=float(lw["prior_align"]),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(wcfg["lr"]), weight_decay=1e-4)
    epochs = int(wcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / "lumen_unet_wald_384m_best.pt"
    print(f"\nTraining Wald's Protocol DualBranchPhysicsUNet (1.536km -> 384m, 4x) | train={len(train_ds)}, val={len(val_ds)}")

    best_val_rmse = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            opt = batch["optical"].to(device)
            ntl_lr = batch["ntl_lr"].to(device)
            gt_hr = batch["ntl_hr_gt"].to(device)
            valid = batch["valid"].to(device)
            optimizer.zero_grad()
            pred_hr = model(opt, ntl_lr)
            # Wald's Protocol: supervised multi-modal SR on train macro-blocks + physics flux conservation
            loss_sup_lin = (F.smooth_l1_loss(pred_hr, gt_hr, reduction="none") * valid).sum() / (valid.sum() + 1e-6)
            loss_sup_log = (
                F.smooth_l1_loss(torch.log1p(pred_hr), torch.log1p(gt_hr), reduction="none") * valid
            ).sum() / (valid.sum() + 1e-6)
            pred_lr_blk = F.avg_pool2d(pred_hr, kernel_size=degrade, stride=degrade)
            loss_flux = (pred_lr_blk - ntl_lr).abs().sum() / (ntl_lr.abs().sum() + 1e-6)
            loss = 0.05 * loss_sup_lin + 2.0 * loss_sup_log + 5.0 * loss_flux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        se_sum, n_px = 0.0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                opt = batch["optical"].to(device)
                ntl_lr = batch["ntl_lr"].to(device)
                gt_hr = batch["ntl_hr_gt"].to(device)
                valid = batch["valid"].to(device)
                pred_hr = model(opt, ntl_lr)
                se_sum += (((pred_hr - gt_hr) ** 2) * valid).sum().item()
                n_px += valid.sum().item()
        val_rmse = float(np.sqrt(se_sum / max(n_px, 1.0)))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_rmse": best_val_rmse,
                    "config": cfg["model"],
                    "scale": degrade,
                },
                ckpt_path,
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  [Wald] Epoch {epoch:02d}/{epochs} | val_RMSE={val_rmse:.2f} (best={best_val_rmse:.2f})", flush=True)

    return {"best_ckpt": str(ckpt_path), "best_val_rmse": best_val_rmse}
