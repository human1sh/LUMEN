from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset

from src.baselines import bicubic_upsample_ntl, index_weighted_disaggregation
from src.bhoonidhi import compute_mndwi, extract_isro_optical_bands, scale_isro_optical_sr
from src.model import DualBranchPhysicsUNet, count_parameters
from src.physics import PhysicsGuidedNTLLoss
from src.preprocessing import compute_spectral_indices
from src.train import set_seed


class InMemoryMultiCityTileDataset(Dataset):
    """Balanced multi-city 256x256 (24 m) / 16x16 (384 m) tile dataset for pan-Indian training."""

    def __init__(self, samples: List[Dict[str, np.ndarray]], augment: bool = True) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        opt = s["optical"].copy()   # (5, 256, 256)
        ntl = s["ntl_lr"].copy()    # (16, 16)
        val = s["valid"].copy()     # (256, 256)

        if self.augment:
            k = np.random.randint(0, 4)
            if k > 0:
                opt = np.rot90(opt, k, axes=(1, 2)).copy()
                ntl = np.rot90(ntl, k, axes=(0, 1)).copy()
                val = np.rot90(val, k, axes=(0, 1)).copy()
            if np.random.rand() < 0.5:
                opt = np.flip(opt, axis=2).copy()
                ntl = np.flip(ntl, axis=1).copy()
                val = np.flip(val, axis=1).copy()

        return {
            "optical": torch.from_numpy(opt),
            "ntl_lr": torch.from_numpy(ntl)[None],
            "valid": torch.from_numpy(val)[None],
        }


def _extract_city_tiles(
    city_name: str,
    extracted_dir: Path,
    viirs_mosaic_path: Path,
    *,
    scale: int = 16,
    tile_lr: int = 16,
    max_tiles_per_city: int = 120,
    min_valid_frac: float = 0.95,
    seed: int = 42,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]]]:
    """
    Extract leak-free macro-block train/val 256x256 (24 m) tiles from a city's ISRO LISS-3 BOA swath
    aligned to the India VIIRS mosaic. Stratified to prioritize urban/lit tiles + balanced background.
    """
    bands = extract_isro_optical_bands(extracted_dir)
    with (
        rasterio.open(bands["green"]) as sg,
        rasterio.open(bands["red"]) as sr,
        rasterio.open(bands["nir"]) as sn,
    ):
        crs = sg.crs
        tf = sg.transform
        h_lr = sg.height // scale
        w_lr = sg.width // scale
        h_hr, w_hr = h_lr * scale, w_lr * scale
        wgs_b = transform_bounds(crs, "EPSG:4326", *sg.bounds)
        dg = sg.read(1, window=Window(0, 0, w_hr, h_hr))
        dr = sr.read(1, window=Window(0, 0, w_hr, h_hr))
        dn = sn.read(1, window=Window(0, 0, w_hr, h_hr))

    has_swir = "swir" in bands
    if has_swir:
        with rasterio.open(bands["swir"]) as ss:
            ds = ss.read(1, window=Window(0, 0, w_hr, h_hr))
    else:
        ds = None

    valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535)
    if ds is not None:
        valid &= (ds > 0) & (ds < 65535)

    b_g = scale_isro_optical_sr(dg, valid) * valid
    b_r = scale_isro_optical_sr(dr, valid) * valid
    b_n = scale_isro_optical_sr(dn, valid) * valid
    ndvi, ndwi = compute_spectral_indices(b_g, b_r, b_n)
    if ds is not None:
        b_s = scale_isro_optical_sr(ds, valid) * valid
        ndwi = compute_mndwi(b_g, b_s)
    ndvi *= valid
    ndwi *= valid
    opt_full = np.stack([b_g, b_r, b_n, ndvi, ndwi], axis=0).astype(np.float32)

    # Align India VIIRS mosaic to this city's exact 384 m grid
    coarse_tf = Affine(tf.a * scale, tf.b, tf.c, tf.d, tf.e * scale, tf.f)
    with rasterio.open(viirs_mosaic_path) as vsrc:
        win = from_bounds(wgs_b[0] - 0.05, wgs_b[1] - 0.05, wgs_b[2] + 0.05, wgs_b[3] + 0.05, vsrc.transform)
        win = win.round_offsets().round_lengths()
        vcrop = vsrc.read(1, window=win).astype(np.float32)
        vcrop_tf = vsrc.window_transform(win)
        vcrs = vsrc.crs

    viirs_lr = np.zeros((h_lr, w_lr), dtype=np.float32)
    reproject(
        source=vcrop,
        destination=viirs_lr,
        src_transform=vcrop_tf,
        src_crs=vcrs,
        dst_transform=coarse_tf,
        dst_crs=crs,
        resampling=Resampling.average,
    )
    viirs_lr = np.maximum(viirs_lr, 0.0)

    # Tile into non-overlapping 16x16 LR (256x256 HR) tiles with 2x2 macro-block spatial split
    candidates: List[Tuple[float, int, int, Dict[str, np.ndarray]]] = []
    for r0 in range(0, h_lr - tile_lr + 1, tile_lr):
        for c0 in range(0, w_lr - tile_lr + 1, tile_lr):
            v_tile = valid[r0 * scale : (r0 + tile_lr) * scale, c0 * scale : (c0 + tile_lr) * scale]
            if float(v_tile.mean()) < min_valid_frac:
                continue
            ntl_t = viirs_lr[r0 : r0 + tile_lr, c0 : c0 + tile_lr]
            opt_t = opt_full[:, r0 * scale : (r0 + tile_lr) * scale, c0 * scale : (c0 + tile_lr) * scale]
            # Macro-block index (2x2 tiles) for leak-free train/val assignment
            mb_r = (r0 // tile_lr) // 2
            mb_c = (c0 // tile_lr) // 2
            score = float(ntl_t.mean())
            candidates.append(
                (
                    score,
                    mb_r,
                    mb_c,
                    {
                        "city": city_name,
                        "optical": opt_t,
                        "ntl_lr": ntl_t.astype(np.float32),
                        "valid": v_tile.astype(np.float32),
                    },
                )
            )

    # Keep the brightest urban/peri-urban tiles (top 70%) + random rural/water tiles (30%) up to max_tiles_per_city
    candidates.sort(key=lambda x: x[0], reverse=True)
    rng = np.random.default_rng(seed)
    if len(candidates) > max_tiles_per_city:
        n_top = int(0.75 * max_tiles_per_city)
        top_part = candidates[:n_top]
        rest = candidates[n_top:]
        rem_idx = rng.choice(len(rest), size=max_tiles_per_city - n_top, replace=False)
        selected = top_part + [rest[i] for i in rem_idx]
    else:
        selected = candidates

    # Assign 85% macro-blocks to train, 15% to val deterministically
    train_samples: List[Dict[str, np.ndarray]] = []
    val_samples: List[Dict[str, np.ndarray]] = []
    for _, mb_r, mb_c, sample in selected:
        h_val = (mb_r * 73856093 ^ mb_c * 19349663) % 20
        if h_val < 3:  # 15% spatial validation
            val_samples.append(sample)
        else:
            train_samples.append(sample)

    print(f"  [{city_name:10s}] Extracted {len(train_samples)} train + {len(val_samples)} val tiles (from {len(candidates)} valid)")
    return train_samples, val_samples


def evaluate_checkpoint_on_nagpur(
    cfg: Dict[str, Any],
    ckpt_path: Path,
    method_label: str,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Run strict zero-shot 4-pillar evaluation of a checkpoint on Nagpur's 24 m LISS-3 scene."""
    root = Path(cfg["project_root"])
    proc_dir = root / "data" / "test" / "nagpur" / "processed"
    scale = int(cfg["grid"]["scale_factor"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    with rasterio.open(proc_dir / "viirs_384m_utm.tif") as sv:
        viirs_lr = np.maximum(sv.read(1).astype(np.float32), 0.0)
        h_lr, w_lr = sv.height, sv.width
    h_hr, w_hr = h_lr * scale, w_lr * scale

    with (
        rasterio.open(proc_dir / "B_green.tif") as sg,
        rasterio.open(proc_dir / "B_red.tif") as sr,
        rasterio.open(proc_dir / "B_nir.tif") as sn,
        rasterio.open(proc_dir / "B_swir.tif") as ss,
    ):
        dg = sg.read(1, window=Window(0, 0, w_hr, h_hr))
        dr = sr.read(1, window=Window(0, 0, w_hr, h_hr))
        dn = sn.read(1, window=Window(0, 0, w_hr, h_hr))
        ds = ss.read(1, window=Window(0, 0, w_hr, h_hr))

    valid = (dg > 0) & (dg < 65535) & (dr > 0) & (dr < 65535) & (dn > 0) & (dn < 65535) & (ds > 0) & (ds < 65535)
    b_g = scale_isro_optical_sr(dg, valid) * valid
    b_r = scale_isro_optical_sr(dr, valid) * valid
    b_n = scale_isro_optical_sr(dn, valid) * valid
    b_s = scale_isro_optical_sr(ds, valid) * valid
    ndvi, _ = compute_spectral_indices(b_g, b_r, b_n)
    mndwi = compute_mndwi(b_g, b_s)
    ndvi *= valid
    mndwi *= valid
    opt_full = np.stack([b_g, b_r, b_n, ndvi, mndwi], axis=0).astype(np.float32)

    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    model.eval()

    pred_full = np.zeros((h_hr, w_hr), dtype=np.float32)
    for r0_lr in range(0, h_lr, tile_lr):
        r1_lr = min(r0_lr + tile_lr, h_lr)
        nh_lr = r1_lr - r0_lr
        for c0_lr in range(0, w_lr, tile_lr):
            c1_lr = min(c0_lr + tile_lr, w_lr)
            nw_lr = c1_lr - c0_lr
            opt_tile = opt_full[:, r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale]
            ntl_tile = viirs_lr[r0_lr:r1_lr, c0_lr:c1_lr]
            ph, pw = tile_lr - nh_lr, tile_lr - nw_lr
            if ph > 0 or pw > 0:
                opt_in = np.pad(opt_tile, ((0, 0), (0, ph * scale), (0, pw * scale)), mode="edge")
                ntl_in = np.pad(ntl_tile, ((0, ph), (0, pw)), mode="edge")
            else:
                opt_in, ntl_in = opt_tile, ntl_tile
            with torch.no_grad():
                p_hr = model(torch.from_numpy(opt_in)[None], torch.from_numpy(ntl_in)[None, None])[0, 0].numpy()
            pred_full[r0_lr * scale : r1_lr * scale, c0_lr * scale : c1_lr * scale] = p_hr[: nh_lr * scale, : nw_lr * scale]

    bic_full = bicubic_upsample_ntl(viirs_lr, scale=scale)
    v_blk = valid.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3)) >= 0.95
    m_water = valid & (mndwi > ndwi_thr)
    m_veg_strict = valid & (ndvi > 0.55) & (~m_water)
    m_built = valid & (ndvi < 0.25) & (mndwi <= ndwi_thr)
    m_nonbuilt = valid & ((ndvi > ndvi_thr) | (mndwi > ndwi_thr))

    bic_w = float(bic_full[m_water].mean())
    bic_vs = float(bic_full[m_veg_strict].mean())
    r_blk = pred_full.reshape(h_lr, scale, w_lr, scale).mean(axis=(1, 3))
    flux_err = float(100.0 * np.abs(r_blk[v_blk] - viirs_lr[v_blk]).sum() / max(viirs_lr[v_blk].sum(), 1e-6))
    flux_bias = float(100.0 * (r_blk[v_blk].sum() - viirs_lr[v_blk].sum()) / max(viirs_lr[v_blk].sum(), 1e-6))
    mw = float(pred_full[m_water].mean())
    mvs = float(pred_full[m_veg_strict].mean())
    mb = float(pred_full[m_built].mean())
    mnb = float(pred_full[m_nonbuilt].mean())
    ucr = mb / max(mnb, 1e-6)
    sb, snb = m_built[::4, ::4], m_nonbuilt[::4, ::4]
    ev = sb | snb
    auc = float(roc_auc_score(sb[ev].astype(np.int32), pred_full[::4, ::4][ev]))

    metrics = {
        "model": method_label,
        "flux_rel_l1_blk_pct": round(flux_err, 3),
        "flux_total_bias_pct": round(flux_bias, 3),
        "water_mean_ntl": round(mw, 3),
        "water_leakage_reduction_pct": round(100.0 * (1.0 - mw / max(bic_w, 1e-6)), 2),
        "veg_strict_mean_ntl": round(mvs, 3),
        "veg_strict_reduction_pct": round(100.0 * (1.0 - mvs / max(bic_vs, 1e-6)), 2),
        "builtup_mean_ntl": round(mb, 2),
        "urban_contrast_ratio": round(ucr, 2),
        "builtup_auc": round(auc, 3),
    }
    return metrics, pred_full


def train_multicity_model(
    cfg: Dict[str, Any],
    epochs: int = 8,
    max_tiles_per_city: int = 120,
) -> Dict[str, Any]:
    """
    Train a 4-City Pan-Indian LUMEN Physics-Guided U-Net on:
      - Delhi NCR (Indo-Gangetic alluvial plains)
      - Pune (Western Ghats / Deccan basalt)
      - Bengaluru (Dense green urban tree canopy)
      - Hyderabad (Deccan plateau + urban lakes)
    Strictly holds out NAGPUR (zero leakage!) and runs head-to-head zero-shot ablation
    comparing 1-City (Delhi) vs. 4-City (Pan-Indian) on Nagpur.
    """
    set_seed(int(cfg["project"]["seed"]))
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg["project_root"])
    viirs_path = Path(cfg["paths"]["viirs_raw"])
    scale = int(cfg["grid"]["scale_factor"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])

    city_dirs = {
        "Delhi_NCR": root / "data" / "train" / "isro_train" / "raw" / "extracted",
        "Pune": root / "data" / "train" / "pune" / "raw" / "extracted",
        "Bengaluru": root / "data" / "train" / "bengaluru" / "raw" / "extracted",
        "Hyderabad": root / "data" / "train" / "hyderabad" / "raw" / "extracted",
    }

    print("=== EXTRACTING BALANCED 4-CITY ISRO LISS-3 BOA TRAINING TILES (NAGPUR HELD OUT) ===")
    all_train: List[Dict[str, np.ndarray]] = []
    all_val: List[Dict[str, np.ndarray]] = []
    used_cities: List[str] = []
    for cname, cdir in city_dirs.items():
        if not cdir.exists():
            raise FileNotFoundError(f"Missing extracted ISRO LISS-3 directory for {cname}: {cdir}")
        tr, va = _extract_city_tiles(
            cname, cdir, viirs_path, scale=scale, tile_lr=tile_lr, max_tiles_per_city=max_tiles_per_city
        )
        all_train.extend(tr)
        all_val.extend(va)
        used_cities.append(cname)

    train_ds = InMemoryMultiCityTileDataset(all_train, augment=True)
    val_ds = InMemoryMultiCityTileDataset(all_val, augment=False)
    bs = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    ).to(device)

    lw = cfg["training"]["loss_weights"]
    criterion = PhysicsGuidedNTLLoss(
        scale=scale,
        psf_sigma=float(cfg["physics"]["psf_sigma_px"]),
        ndwi_thresh=float(cfg["physics"]["ndwi_water_thresh"]),
        ndvi_thresh=float(cfg["physics"]["ndvi_veg_thresh"]),
        w_flux=float(lw["flux"]),
        w_water=float(lw["water"]),
        w_veg=float(lw["veg"]),
        w_tv_edge=float(lw["tv_edge"]),
        w_prior=float(lw["prior_align"]),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    best_4city_path = ckpt_dir / "lumen_unet_isro_4city_24m_best.pt"
    print(f"\nTraining 4-City LUMEN U-Net on {used_cities} | device={device} | params={count_parameters(model):,}")
    print(f"  Total train tiles: {len(train_ds)} | val tiles: {len(val_ds)} | epochs: {epochs}")

    best_val = float("inf")
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for batch in train_loader:
            opt = batch["optical"].to(device)
            ntl_lr = batch["ntl_lr"].to(device)
            val_m = batch["valid"].to(device)
            optimizer.zero_grad()
            pred = model(opt, ntl_lr)
            loss, m = criterion(pred, ntl_lr, opt, val_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            b = opt.shape[0]
            tr_loss += m["loss_total"] * b
            n_tr += b
        scheduler.step()
        tr_loss /= max(n_tr, 1)

        model.eval()
        va_loss, va_flux, va_wat, n_va = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                opt = batch["optical"].to(device)
                ntl_lr = batch["ntl_lr"].to(device)
                val_m = batch["valid"].to(device)
                pred = model(opt, ntl_lr)
                _, m = criterion(pred, ntl_lr, opt, val_m)
                b = opt.shape[0]
                va_loss += m["loss_total"] * b
                va_flux += m["rel_flux_blk"] * b
                va_wat += m["loss_water"] * b
                n_va += b
        va_loss /= max(n_va, 1)
        va_flux /= max(n_va, 1)
        va_wat /= max(n_va, 1)

        elapsed = round(time.time() - t0, 1)
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val,
                    "train_cities": used_cities,
                    "held_out_city": "Nagpur",
                    "config": cfg["model"],
                    "scale": scale,
                },
                best_4city_path,
            )
            mark = " *"
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4), "val_flux_err_pct": round(100.0 * va_flux, 3), "elapsed_s": elapsed})
        print(f"  Epoch {epoch:02d}/{epochs} | tr={tr_loss:.4f} | va={va_loss:.4f} | va_flux={100*va_flux:.2f}% | va_water={va_wat:.4f} | {elapsed:.0f}s{mark}", flush=True)

    # Head-to-head Zero-Shot Evaluation on HELD-OUT NAGPUR
    ckpt_1city = ckpt_dir / "lumen_unet_isro_24m_best.pt"
    m_1city, pred_1 = evaluate_checkpoint_on_nagpur(cfg, ckpt_1city, "LUMEN 1-City (Delhi -> Zero-Shot Nagpur)")
    m_4city, pred_4 = evaluate_checkpoint_on_nagpur(cfg, best_4city_path, "LUMEN 4-City (Delhi+Pune+Blr+Hyd -> Zero-Shot Nagpur)")

    rep_dir = Path(cfg["paths"]["outputs_dir"]) / "reports"
    fig_dir = Path(cfg["paths"]["outputs_dir"]) / "figures"
    ablation_df = pd.DataFrame([m_1city, m_4city])
    ablation_csv = rep_dir / "nagpur_1city_vs_4city_ablation.csv"
    ablation_df.to_csv(ablation_csv, index=False)

    # Comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=170)
    vmax = max(float(np.percentile(np.log1p(pred_4), 99.5)), 1.0)
    axes[0].imshow(np.log1p(pred_1), cmap="inferno", vmin=0.0, vmax=vmax)
    axes[0].set_title(f"1-City Zero-Shot (Delhi → Nagpur)\nFlux={m_1city['flux_rel_l1_blk_pct']}% | Water↓={m_1city['water_leakage_reduction_pct']}% | AUC={m_1city['builtup_auc']}", fontsize=9.2, fontweight="bold")
    axes[1].imshow(np.log1p(pred_4), cmap="inferno", vmin=0.0, vmax=vmax)
    axes[1].set_title(f"4-City Zero-Shot (Del+Pun+Blr+Hyd → Nagpur)\nFlux={m_4city['flux_rel_l1_blk_pct']}% | Water↓={m_4city['water_leakage_reduction_pct']}% | AUC={m_4city['builtup_auc']}", fontsize=9.2, fontweight="bold")
    diff = pred_4 - pred_1
    dlim = max(float(np.percentile(np.abs(diff), 98)), 5.0)
    im = axes[2].imshow(diff, cmap="RdBu_r", vmin=-dlim, vmax=dlim)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03, label="4-City − 1-City NTL")
    axes[2].set_title("4-City − 1-City Radiance Refinement\nRed = Sharper Urban | Blue = Tighter Suppression", fontsize=9.5, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    ablation_fig = fig_dir / "nagpur_1city_vs_4city_ablation.png"
    fig.savefig(ablation_fig, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "train_cities": used_cities,
        "held_out_test_city": "Nagpur",
        "train_tiles": len(train_ds),
        "val_tiles": len(val_ds),
        "best_ckpt": str(best_4city_path),
        "ablation": [m_1city, m_4city],
        "history": history,
        "outputs": {"ablation_csv": str(ablation_csv), "ablation_fig": str(ablation_fig)},
    }
    with open(rep_dir / "nagpur_4city_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== 4-CITY PAN-INDIAN ZERO-SHOT ABLATION ON NAGPUR ===")
    print(ablation_df.to_string(index=False))
    return summary
