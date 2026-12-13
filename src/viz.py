from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

from src.baselines import bicubic_upsample_ntl, index_weighted_disaggregation
from src.model import DualBranchPhysicsUNet


def _make_false_color(optical: np.ndarray) -> np.ndarray:
    """Create a crisp NIR-Red-Green (B5, B4, B3) false-color composite for visual reference."""
    rgb = np.stack([optical[2], optical[1], optical[0]], axis=-1).astype(np.float32)
    out = np.zeros_like(rgb)
    for c in range(3):
        lo, hi = np.percentile(rgb[..., c], [2, 98])
        out[..., c] = np.clip((rgb[..., c] - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    return out


def generate_comparison_figures(cfg: Dict[str, Any]) -> List[str]:
    """
    Generate publication-quality comparison panels:
      1. Multi-site 5-column comparison (Delhi Urban Core, Highway/Peri-Urban Corridor,
         Yamuna River & Park Boundary): Optical False-Color | Raw VIIRS 480m |
         Bicubic 30m | Index Baseline 30m | Physics-Guided Dual-Branch U-Net 30m.
      2. Leak-free spatial split map + training convergence curves.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])
    ndwi_thr = float(cfg["physics"]["ndwi_water_thresh"])
    ndvi_thr = float(cfg["physics"]["ndvi_veg_thresh"])

    fig_dir = Path(paths["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(paths["tile_index"])
    ckpt_path = Path(paths["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    model.eval()

    # Select 3 representative tiles:
    # (A) Brightest urban core (prefer test/val or overall brightest Delhi core)
    # (B) Highway / peri-urban corridor from held-out test split (moderate-high NTL, mixed veg/built)
    # (C) Yamuna River / water + park boundary (high water_frac AND illuminated NTL > 25)
    test_df = df[df["split"] == "test"]
    tile_core = df.sort_values("mean_ntl", ascending=False).iloc[0]
    tile_corridor = test_df.sort_values("mean_ntl", ascending=False).iloc[0]
    water_candidates = df[(df["mean_ntl"] > 25.0) & (df["water_frac"] > 0.01) & (df["water_frac"] < 0.25)].sort_values(
        "water_frac", ascending=False
    )
    tile_river = None
    for _, cand in water_candidates.iterrows():
        opt_c = np.load(cand["path"])["optical"].astype(np.float32)
        if float(opt_c[0].mean()) < 0.25:  # skip cloudy tiles
            tile_river = cand
            break
    if tile_river is None:
        tile_river = df.sort_values("water_frac", ascending=False).iloc[0]

    selected = [
        ("Delhi Urban Core (Megacity)", tile_core),
        ("Test-Split Urban/Highway Corridor", tile_corridor),
        ("Yamuna River & Green Boundary", tile_river),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(18, 10.5), dpi=180)
    col_titles = [
        "ISRO LISS-3 BOA (NIR-R-G)\n24 m (Red=Veg, Dark=Water)",
        "Raw VIIRS Black Marble\n384 m Aligned Grid",
        "Bicubic Upsampling\n24 m Baseline",
        "Optical-Index Disaggregation\n24 m Classical Baseline",
        "LUMEN Physics-Guided U-Net\n24 m HD-NTL (Ours)",
    ]

    for r_idx, (label, row) in enumerate(selected):
        d = np.load(row["path"])
        opt = d["optical"].astype(np.float32)
        ntl_lr = d["ntl_lr"].astype(np.float32)

        fc = _make_false_color(opt)
        raw_up = np.repeat(np.repeat(ntl_lr, scale, axis=0), scale, axis=1)
        bic = bicubic_upsample_ntl(ntl_lr, scale=scale)
        idx_hr = index_weighted_disaggregation(ntl_lr, opt, scale=scale, ndwi_thresh=ndwi_thr, ndvi_thresh=ndvi_thr)
        with torch.no_grad():
            unet_hr = model(torch.from_numpy(opt)[None], torch.from_numpy(ntl_lr)[None, None])[0, 0].numpy()

        # Shared log1p color scale per row for fair visual comparison
        vmax = float(np.percentile(np.log1p(np.maximum(unet_hr, bic)), 99.5))
        vmax = max(vmax, 1.0)

        imgs = [fc, np.log1p(raw_up), np.log1p(bic), np.log1p(idx_hr), np.log1p(unet_hr)]
        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(img)
            else:
                im = ax.imshow(img, cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(
                    f"{label}\n({row['tile_id']}, {row['split']})\nmean NTL={row['mean_ntl']:.0f}",
                    fontsize=9,
                    fontweight="bold",
                )

    plt.tight_layout()
    comp_path = fig_dir / "comparison_3sites.png"
    fig.savefig(comp_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Spatial Split Map & Training Curves
    saved = [str(comp_path)]
    hist_path = Path(paths["reports_dir"]) / "train_history_30m.json"
    with rasterio.open(paths["viirs_coarse"]) as vs, rasterio.open(paths["split_map"]) as sm:
        viirs_480m = vs.read(1)
        split_map = sm.read(1)

    fig2, ax2 = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    ax2[0].imshow(np.log1p(np.maximum(viirs_480m, 0)), cmap="gray", alpha=0.85)
    # Overlay train=blue, val=orange, test=lime
    overlay = np.zeros((*split_map.shape, 4), dtype=np.float32)
    overlay[split_map == 1] = [0.15, 0.45, 0.95, 0.38]  # train
    overlay[split_map == 2] = [1.00, 0.65, 0.00, 0.55]  # val
    overlay[split_map == 3] = [0.10, 0.90, 0.30, 0.60]  # test
    ax2[0].imshow(overlay)
    ax2[0].set_title("Leak-Free Macro-Block Spatial Splits (384 m)\nBlue=Train | Orange=Val | Green=Test", fontsize=10, fontweight="bold")
    ax2[0].set_xticks([])
    ax2[0].set_yticks([])

    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        ep = [h["epoch"] for h in hist]
        ax2[1].plot(ep, [h["train_loss"] for h in hist], label="Train Physics Loss", linewidth=2)
        ax2[1].plot(ep, [h["val_loss"] for h in hist], label="Val Physics Loss", linewidth=2)
        ax2_r = ax2[1].twinx()
        ax2_r.plot(ep, [h["val_flux_err_pct"] for h in hist], color="crimson", linestyle="--", label="Val Flux Error (%)")
        ax2[1].set_xlabel("Epoch")
        ax2[1].set_ylabel("Composite Physics Loss")
        ax2_r.set_ylabel("Relative Radiance Conservation Error (%)", color="crimson")
        ax2[1].set_title("Physics-Guided U-Net Training & Flux Conservation", fontsize=10, fontweight="bold")
        ax2[1].grid(True, alpha=0.3)
        lines1, labels1 = ax2[1].get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2[1].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    plt.tight_layout()
    diag_path = fig_dir / "splits_and_training.png"
    fig2.savefig(diag_path, bbox_inches="tight")
    plt.close(fig2)
    saved.append(str(diag_path))

    print(f"Saved figures:\n  - {comp_path}\n  - {diag_path}")
    return saved
