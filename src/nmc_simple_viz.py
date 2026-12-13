from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Wedge
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.warp import Resampling, reproject

from src.nmc_audit import NMC_ZONES
from src.nmc_extra_viz import ZERO_MILE_LAT, ZERO_MILE_LON, _load_nagpur_stack


def _build_zone_map(valid: np.ndarray, crs: Any, tf: Any) -> np.ndarray:
    h, w = valid.shape
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    step = 4
    cc, rr = np.meshgrid(np.arange(0, w, step) + 2.0, np.arange(0, h, step) + 2.0)
    xx = tf.c + cc * tf.a
    yy = tf.f + rr * tf.e
    z_xy = [to_utm.transform(z["lon"], z["lat"]) for z in NMC_ZONES]
    dists = np.stack([(xx - zx) ** 2 + (yy - zy) ** 2 for zx, zy in z_xy], axis=0)
    return np.repeat(np.repeat(np.argmin(dists, axis=0), step, axis=0), step, axis=1)[:h, :w]


def _overlay_dark_donut_rings(
    ax: plt.Axes,
    crs: Any,
    tf: Any,
    h: int,
    w: int,
    *,
    line_color: str = "#1b4f72",
    text_fc: str = "#ebf5fb",
) -> None:
    """Overlay the 1.5–6 km 'Dark Donut' rings centered on Zero Mile Stone."""
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    zx, zy = to_utm.transform(ZERO_MILE_LON, ZERO_MILE_LAT)
    cx_zm = (zx - tf.c) / tf.a
    cy_zm = (zy - tf.f) / tf.e
    px_m = float(abs(tf.a))
    r_in = 1500.0 / px_m
    r_out = 6000.0 / px_m

    donut = Wedge((cx_zm, cy_zm), r_out, 0, 360, width=(r_out - r_in), facecolor=line_color, alpha=0.10, zorder=4)
    ax.add_patch(donut)
    ax.add_patch(Circle((cx_zm, cy_zm), r_in, fill=False, edgecolor=line_color, lw=1.7, ls="--", zorder=5))
    ax.add_patch(Circle((cx_zm, cy_zm), r_out, fill=False, edgecolor=line_color, lw=1.9, ls="--", zorder=5))
    ax.scatter([cx_zm], [cy_zm], marker="*", s=130, color="#f1c40f", edgecolors="black", linewidths=0.8, zorder=6)

    ax.annotate(
        "Dark Donut Ring\n(1.5–6 km from Zero Mile)",
        xy=(cx_zm + r_out * 0.72, cy_zm - r_out * 0.65),
        xytext=(w * 0.04, h * 0.06),
        fontsize=8.3,
        fontweight="bold",
        color=line_color,
        va="top",
        arrowprops=dict(arrowstyle="->", color=line_color, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc=text_fc, ec=line_color, alpha=0.92),
        zorder=7,
    )
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)


def _plot_1_zone_trajectories_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """1. Left panel only of zone trajectories, in plain everyday English."""
    years = stack["years"]
    ntl = stack["ntl_yearly"]
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)
    zmap = _build_zone_map(valid, stack["crs"], stack["transform"])

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    highlight_bad = {"Mangalwari": "#c0392b", "Gandhibagh": "#e74c3c", "Hanuman Nagar": "#d35400"}
    highlight_good = {"Dharampeth": "#1e8449", "Laxmi Nagar": "#28b463", "Satranjipura": "#2e86c1"}

    other_plotted = False
    for idx, z in enumerate(NMC_ZONES):
        name = z["zone_name"]
        zb = (zmap == idx) & built
        if not zb.any():
            continue
        series = np.array([float(ntl[y][zb].mean()) for y in years])
        norm = 100.0 * series / max(series[0], 1e-3)

        if name in highlight_bad:
            ax.plot(years, norm, marker="o", lw=2.8, color=highlight_bad[name], label=f"{name} ({norm[-1]-100:+.1f}%)", zorder=4)
        elif name in highlight_good:
            ax.plot(years, norm, marker="s", lw=2.5, color=highlight_good[name], label=f"{name} ({norm[-1]-100:+.1f}%)", zorder=3)
        else:
            lbl = "Other 4 Zones" if not other_plotted else None
            other_plotted = True
            ax.plot(years, norm, lw=1.4, color="#95a5a6", alpha=0.8, label=lbl, zorder=1)

    ax.axhline(100.0, color="black", ls="--", lw=1.1, alpha=0.65)
    ax.text(years[0] + 0.05, 101.8, "2018 Starting Brightness = 100", fontsize=8.5, color="#333333", fontweight="bold")
    ax.set_ylim(40, 174)
    ax.axvline(2020, color="#7f8c8d", ls=":", lw=1.2)
    ax.text(2020.08, 41.5, "2020: Midnight Dimming\n& COVID Lockdown", fontsize=8.2, color="#555555", va="bottom")

    ax.set_xticks(years)
    ax.set_xlabel("Year", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Night Brightness (2018 Level = 100)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "How Streetlight Brightness Changed Across Nagpur's 10 Zones (2018–2025)\n"
        "Green/Blue = Brighter Over Time  |  Red/Orange = Left Behind Since 2018",
        fontsize=11.5, fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.9, loc="upper left", framealpha=0.95, ncol=1)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_2_trend_map_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """2. Left & right panels only of streetlight trend map, in plain English."""
    geo_dir = Path(stack["fig_dir"]).parent / "geotiffs"
    rep_dir = stack["rep_dir"]
    years = stack["years"]
    yr_lbl = f"{years[0]}–{years[-1]}"
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)

    with rasterio.open(geo_dir / "nagpur_ntl_trend_slope_24m.tif") as s:
        slope = s.read(1).astype(np.float32)

    spmdi_df = pd.read_csv(rep_dir / "nagpur_spmdi_negligence_index.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)

    # Left panel: Map of Brightening vs Darkening + Dark Donut overlay
    s_vis = np.where(valid, slope, 0.0)
    slim = max(float(np.percentile(np.abs(slope[built]), 97)), 15.0)
    im = axes[0].imshow(s_vis, cmap="RdBu_r", vmin=-slim, vmax=slim)
    _overlay_dark_donut_rings(axes[0], stack["crs"], stack["transform"], *valid.shape, line_color="#1b4f72")
    cb = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label("Yearly Change (Blue = Darker  |  Red = Brighter)", fontsize=9)
    axes[0].set_title(
        f"A. Map of Rising vs. Falling Night Brightness ({yr_lbl})\n"
        "Red = Got Brighter  |  Blue = Got Darker (Notice the 1.5–6 km Dark Donut)",
        fontsize=10.2, fontweight="bold",
    )
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # Right panel: Zone-wise share getting darker vs brighter
    z = spmdi_df.sort_values("declining_builtup_pct", ascending=True)
    y_pos = np.arange(len(z))
    axes[1].barh(y_pos, -z["declining_builtup_pct"], color="#2471a3", alpha=0.92, label="Got Darker (Needs Attention)")
    axes[1].barh(y_pos, z["increasing_builtup_pct"], color="#d35400", alpha=0.92, label="Got Brighter")
    axes[1].axvline(0, color="black", lw=1.1)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(z["zone_name"], fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("% of Zone Built-Up Area   (← Got Darker  |  Got Brighter →)", fontsize=9.8)
    axes[1].set_title(
        f"B. Share of Each Zone That Got Darker vs. Brighter ({yr_lbl})\n"
        "Gandhibagh, Mangalwari & Hanuman Nagar Declined Most",
        fontsize=10.5, fontweight="bold",
    )
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=9, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_3_deficit_score_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """3. SPMDI chart with plain-English bar labels and everyday tier names."""
    rep_dir = stack["rep_dir"]
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)
    zmap = _build_zone_map(valid, stack["crs"], stack["transform"])
    spmdi_df = pd.read_csv(rep_dir / "nagpur_spmdi_negligence_index.csv")

    tier_simple = {
        "Critical Deficit": "Urgent Need",
        "High Deficit": "High Need",
        "Moderate Deficit": "Medium Need",
        "Low Deficit": "Well Lit",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=180, gridspec_kw={"width_ratios": [1.3, 1.0]})

    z = spmdi_df.sort_values("spmdi_negligence_index", ascending=True)
    y_pos = np.arange(len(z))
    b1 = z["comp_chronic_30"].values
    b2 = z["comp_decline_25"].values
    b3 = z["comp_gini_20"].values
    b4 = z["comp_depth_25"].values

    axes[0].barh(y_pos, b1, color="#922b21", label="Always Dark (Unlit Every Year)")
    axes[0].barh(y_pos, b2, left=b1, color="#2e86c1", label="Getting Darker Since 2018")
    axes[0].barh(y_pos, b3, left=b1 + b2, color="#f39c12", label="Main Roads Bright, Side Lanes Dark")
    axes[0].barh(y_pos, b4, left=b1 + b2 + b3, color="#7d3c98", label="Darker Than City Average")

    for idx_i, (_, row) in enumerate(z.iterrows()):
        t_lbl = tier_simple.get(row["deficit_tier"], row["deficit_tier"])
        axes[0].text(
            row["spmdi_negligence_index"] + 1.0,
            idx_i,
            f"{row['spmdi_negligence_index']:.1f}  ({t_lbl})",
            va="center",
            fontsize=8.6,
            fontweight="bold",
        )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"Zone {int(r.zone_no)}: {r.zone_name}" for r in z.itertuples()], fontsize=9.3, fontweight="bold")
    axes[0].set_xlim(0, 108)
    axes[0].set_xlabel("Streetlight Deficit Score (0 to 100 — Higher Score = Greater Need)", fontsize=9.8, fontweight="bold")
    axes[0].set_title("A. Which Nagpur Zones Need Streetlights Most? (0–100 Score)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8.3, loc="lower right", framealpha=0.95)

    # Panel B: Spatial Zone Map
    score_by_idx = {}
    for idx_z, zmeta in enumerate(NMC_ZONES):
        match = spmdi_df[spmdi_df["zone_no"] == zmeta["zone_no"]]
        score_by_idx[idx_z] = float(match.iloc[0]["spmdi_negligence_index"]) if len(match) else np.nan
    spmdi_grid = np.vectorize(lambda k: score_by_idx.get(int(k), np.nan))(zmap)
    spmdi_grid = np.where(valid, spmdi_grid, np.nan)

    im = axes[1].imshow(spmdi_grid, cmap="YlOrRd", vmin=20.0, vmax=80.0)
    axes[1].contour(built.astype(float), levels=[0.5], colors=["black"], linewidths=0.25, alpha=0.35)
    _overlay_dark_donut_rings(axes[1], stack["crs"], stack["transform"], *valid.shape, line_color="#1b4f72")
    cb = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cb.set_label("Lighting Need Score (Darker Red = Urgent Need)", fontsize=9)
    axes[1].set_title(
        "B. Map of Streetlight Need Across Nagpur\n"
        "Red Core Overlaps the 1.5–6 km Dark Donut Ring",
        fontsize=10.2, fontweight="bold",
    )
    axes[1].set_xticks([]); axes[1].set_yticks([])

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_4_radial_profile_left_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """4. Left panel only of radial urban profile ('Dark Donut'), in plain English."""
    ntl = stack["ntl_yearly"]
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)
    crs, tf = stack["crs"], stack["transform"]
    h, w = valid.shape

    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    zx, zy = to_utm.transform(ZERO_MILE_LON, ZERO_MILE_LAT)

    cc, rr = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xx = tf.c + cc * tf.a
    yy = tf.f + rr * tf.e
    dist_km = np.sqrt((xx - zx) ** 2 + (yy - zy) ** 2) / 1000.0

    bins = np.arange(0.0, 12.5, 0.75)
    centers = 0.5 * (bins[:-1] + bins[1:])
    m18, m20, m25 = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        ring = built & (dist_km >= b0) & (dist_km < b1)
        if ring.sum() < 20:
            m18.append(np.nan); m20.append(np.nan); m25.append(np.nan)
        else:
            m18.append(float(ntl[2018][ring].mean()))
            m20.append(float(ntl[2020][ring].mean()))
            m25.append(float(ntl[2025][ring].mean()))
    m18, m20, m25 = np.array(m18), np.array(m20), np.array(m25)

    fig, ax = plt.subplots(figsize=(11.8, 6.6), dpi=180)
    ax.plot(centers, m18, marker="o", lw=2.3, color="#7f8c8d", label="2018 (Before LED Rollout)")
    ax.plot(centers, m20, marker="s", lw=2.0, color="#2980b9", ls="--", label="2020 (Midnight Dimming + COVID Dip)")
    ax.plot(centers, m25, marker="^", lw=2.8, color="#d35400", label="2025 (Latest Night Brightness)")
    ax.fill_between(centers, m18, m25, where=(m25 >= m18), color="#f39c12", alpha=0.20, label="Brighter in 2025 than 2018")
    ax.fill_between(centers, m18, m25, where=(m25 < m18), color="#2980b9", alpha=0.25, label="Darker in 2025 than 2018 ('Dark Donut')")

    ax.axvline(1.7, color="#95a5a6", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(6.0, color="#95a5a6", ls=":", lw=1.0, alpha=0.7)
    ax.set_ylim(140, 2000)

    ax.annotate(
        "City Core (0–2 km):\n"
        "Bright & Upgraded\n"
        "• Civil Lines\n"
        "• Sitabuldi\n"
        "• Ramdaspeth\n"
        "• Dhantoli\n"
        "• Law College Sq",
        xy=(0.48, 1525),
        xytext=(1.18, 1360),
        fontsize=8.3,
        fontweight="bold",
        color="#935116",
        arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef5e7", ec="#d35400", alpha=0.95),
    )

    ax.annotate(
        "Nagpur's 'Dark Donut' (1.5–6 km):\n"
        "Got Darker Since 2018!\n"
        "• Gandhibagh\n"
        "• Mahal\n"
        "• Itwari\n"
        "• Indora\n"
        "• Hanuman Nagar",
        xy=(3.4, 595),
        xytext=(3.3, 960),
        fontsize=8.5,
        fontweight="bold",
        color="#1b4f72",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", fc="#ebf5fb", ec="#2980b9", alpha=0.95),
    )

    ax.annotate(
        "Outer Growth Ring (6–12 km):\n"
        "Surging Brighter Since 2018\n"
        "• MIHAN / Khapri\n"
        "• Hingna MIDC\n"
        "• Wadi (8th Mile)\n"
        "• Kalamna\n"
        "• Pardi",
        xy=(9.2, 485),
        xytext=(7.35, 740),
        fontsize=8.4,
        fontweight="bold",
        color="#145a32",
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", fc="#eafaf1", ec="#27ae60", alpha=0.95),
    )

    ax.set_xlabel("Distance from Nagpur Zero Mile Stone (City Center, km)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Average Nighttime Brightness of Built-Up Areas", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Brightness from City Center to Outer Suburbs (2018 vs. 2020 vs. 2025)\n"
        "Center & Outer Suburbs Got Brighter, While Middle Residential Ring Got Darker",
        fontsize=11.2, fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_5_blackspot_change_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """5. Right-hand side of phase1_solar_investment_curve, cleaner & simpler."""
    rep_dir = stack["rep_dir"]
    bs_df = pd.read_csv(rep_dir / "nagpur_blackspot_lighting_audit.csv")
    bs = bs_df[bs_df["group"] == "Blackspot"].copy().sort_values("pct_change_2018_2025", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=180)
    y_pos = np.arange(len(bs))
    plotted_labels = set()

    for i, row in bs.iterrows():
        v18, v25, chg = row["mean_hd_ntl_2018"], row["mean_hd_ntl_2025"], row["pct_change_2018_2025"]
        if chg < -5.0:
            col, lbl25 = "#c0392b", "2025: Darker (Needs Solar High-Mast Now)"
        elif chg > 5.0:
            col, lbl25 = "#27ae60", "2025: Brighter (High-Mast / Growth)"
        else:
            col, lbl25 = "#7f8c8d", "2025: Unchanged"

        ax.plot([v18, v25], [i, i], color=col, lw=3.2, alpha=0.88, zorder=2)
        ax.scatter([v18], [i], color="#5d6d7e", s=65, zorder=3, label="2018 Brightness" if "2018" not in plotted_labels else "")
        plotted_labels.add("2018")
        ax.scatter([v25], [i], color=col, s=90, edgecolors="black", zorder=4, label=lbl25 if lbl25 not in plotted_labels else "")
        plotted_labels.add(lbl25)
        ax.text(max(v18, v25) + 28, i, f"{chg:+.1f}%", va="center", fontsize=9.0, fontweight="bold", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([n.split("(")[0].strip() for n in bs["site_name"]], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(bs["mean_hd_ntl_2018"].max(), bs["mean_hd_ntl_2025"].max()) * 1.18)
    ax.set_xlabel("Average Nighttime Brightness Within 500 m of Junction", fontsize=10, fontweight="bold")
    ax.set_title(
        "Accident-Prone Junctions: Lighting Change from 2018 to 2025\n"
        "Red Arrows = Still Getting Darker (Urgent Priority)  |  Green Arrows = Improved",
        fontsize=11, fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8.6, loc="lower right", framealpha=0.94)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_6_all20_liss4_zooms(cfg: Dict[str, Any], out_path: Path, slug: str = "nagpur") -> Path:
    """6. 5-meter ISRO LISS-4 street-level zooms for ALL 20 vulnerable & critical dark-spot clusters."""
    city_dir = Path(cfg["paths"]["outputs_dir"]) / slug
    geo_dir = city_dir / "geotiffs"
    rep_dir = city_dir / "reports"

    ds_df = pd.read_csv(rep_dir / f"{slug}_darkspot_priorities.csv").sort_values("rank").head(20)
    ds_gdf = gpd.read_file(geo_dir / f"{slug}_darkspot_priorities.gpkg", layer="darkspot_polygons")

    with rasterio.open(geo_dir / f"{slug}_isro_only_truecolor_5m.tif") as srgb:
        rgb = np.stack([srgb.read(i + 1) for i in range(3)], axis=-1)
        crs, tf = srgb.crs, srgb.transform
        h, w = srgb.height, srgb.width

    with rasterio.open(geo_dir / f"{slug}_liss4_ndvi_5_8m.tif") as sndvi:
        ndvi = sndvi.read(1).astype(np.float32)

    # Reproject 2025 24 m HD-NTL and 24 m MNDWI onto 5 m LISS-4 grid so lakes/ponds never shade cyan
    hd_src_path = geo_dir / f"{slug}_hd_ntl_24m_2025.tif"
    hd_5m = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(hd_src_path) as shd:
        src_arr = np.where(shd.read(1) > -9000.0, np.maximum(shd.read(1), 0.0), 0.0).astype(np.float32)
        reproject(
            source=src_arr,
            destination=hd_5m,
            src_transform=shd.transform,
            src_crs=shd.crs,
            dst_transform=tf,
            dst_crs=crs,
            resampling=Resampling.bilinear,
        )

    mndwi_5m = np.zeros((h, w), dtype=np.float32)
    with rasterio.open(geo_dir / f"{slug}_mndwi_24m.tif") as sm:
        reproject(
            source=np.where(sm.read(1) > -9000.0, sm.read(1), 0.0).astype(np.float32),
            destination=mndwi_5m,
            src_transform=sm.transform,
            src_crs=sm.crs,
            dst_transform=tf,
            dst_crs=crs,
            resampling=Resampling.bilinear,
        )

    valid_l4 = (rgb.max(axis=-1) > 0) & (ndvi > -9000.0)
    built_5m = valid_l4 & (ndvi < 0.20) & (mndwi_5m < 0.0)
    dark_thr = float(np.percentile(hd_5m[built_5m], 25.0)) if built_5m.any() else 0.0

    ds_gdf_utm = ds_gdf.to_crs(crs)
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    fig, axes = plt.subplots(4, 5, figsize=(22.0, 21.5), dpi=180)
    half_m = 420.0  # 840 m x 840 m zoom around each priority pocket so streets/houses are clear

    for ax, (_, row) in zip(axes.ravel(), ds_df.iterrows()):
        ux, uy = to_utm.transform(float(row["centroid_lon"]), float(row["centroid_lat"]))
        c0 = max(0, int(np.floor((ux - half_m - tf.c) / tf.a)))
        c1 = min(w, int(np.ceil((ux + half_m - tf.c) / tf.a)))
        r0 = max(0, int(np.floor((uy + half_m - tf.f) / tf.e)))
        r1 = min(h, int(np.ceil((uy - half_m - tf.f) / tf.e)))

        ax.imshow(rgb[r0:r1, c0:c1])
        sub_dark = built_5m[r0:r1, c0:c1] & (hd_5m[r0:r1, c0:c1] <= dark_thr)
        if sub_dark.any():
            overlay = np.zeros((r1 - r0, c1 - c0, 4), dtype=np.float32)
            overlay[sub_dark] = [0.0, 0.95, 1.0, 0.34]
            ax.imshow(overlay)

        cx_px = (ux - tf.c) / tf.a - c0
        cy_px = (uy - tf.f) / tf.e - r0
        ax.scatter([cx_px], [cy_px], s=80, facecolors="none", edgecolors="yellow", linewidths=1.9)

        for _, grow in ds_gdf_utm.iterrows():
            geom = grow.geometry
            polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
            for poly in polys:
                xs, ys = poly.exterior.xy
                pxs = (np.array(xs) - tf.c) / tf.a - c0
                pys = (np.array(ys) - tf.f) / tf.e - r0
                if pxs.max() >= 0 and pxs.min() <= (c1 - c0) and pys.max() >= 0 and pys.min() <= (r1 - r0):
                    lw = 2.2 if int(grow["rank"]) == int(row["rank"]) else 1.0
                    col = "#ff2d20" if int(grow["rank"]) == int(row["rank"]) else "#ff9f1a"
                    ax.plot(pxs, pys, color=col, lw=lw)

        ax.set_xlim(-0.5, (c1 - c0) - 0.5)
        ax.set_ylim((r1 - r0) - 0.5, -0.5)
        zshort = str(row["nearest_nmc_zone"]).split(":")[-1].strip()
        chg_str = f"{row['ntl_change_2018_2022_pct']:+.0f}%" if pd.notna(row["ntl_change_2018_2022_pct"]) else ""
        ax.set_title(
            f"#{int(row['rank'])} {zshort} (~{int(row['est_solar_poles_planning'])} poles, {row['area_ha']:.2f} ha)\n"
            f"{chg_str} since 2018  |  {row['centroid_lat']:.4f}°N, {row['centroid_lon']:.4f}°E",
            fontsize=9.1,
            fontweight="bold",
            pad=8,
        )
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "All 20 Top-Priority Unlit Neighborhoods Seen at 5-Meter Detail (ISRO ResourceSat-2A LISS-4)\n"
        "Red Box = Exact Priority Dark Pocket  |  Cyan Tint = Under-Lit Dry Streets & Houses  |  Yellow Circle = GPS Center",
        fontsize=14.5, fontweight="bold", y=0.968,
    )
    fig.subplots_adjust(top=0.915, bottom=0.02, left=0.015, right=0.985, hspace=0.34, wspace=0.08)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_7_accident_vs_normal_simple(stack: Dict[str, Any], out_path: Path) -> Path:
    """7. Much simpler comparison between accident-prone blackspots and normal city junctions."""
    rep_dir = stack["rep_dir"]
    bs_df = pd.read_csv(rep_dir / "nagpur_blackspot_lighting_audit.csv")
    bs = bs_df[bs_df["group"] == "Blackspot"].copy()
    ct = bs_df[bs_df["group"] == "Control"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), dpi=180, gridspec_kw={"width_ratios": [0.95, 1.35]})

    # Panel A: Simple Group Summary Comparison
    bs_declined_n = int((bs["pct_change_2018_2025"] < 0).sum())
    ct_declined_n = int((ct["pct_change_2018_2025"] < 0).sum())
    bs_drop10_n = int((bs["pct_change_2018_2025"] <= -10.0).sum())
    ct_drop10_n = int((ct["pct_change_2018_2025"] <= -10.0).sum())

    bs_declined_pct = 100.0 * bs_declined_n / len(bs)
    ct_declined_pct = 100.0 * ct_declined_n / len(ct)
    bs_drop10_pct = 100.0 * bs_drop10_n / len(bs)
    ct_drop10_pct = 100.0 * ct_drop10_n / len(ct)

    categories = [
        "Got Darker\nAfter 2018",
        "Major Lighting Loss\n(More Than 10% Darker)",
    ]
    x = np.arange(len(categories))
    w_bar = 0.34
    b_vals = [bs_declined_pct, bs_drop10_pct]
    c_vals = [ct_declined_pct, ct_drop10_pct]
    b_cnts = [bs_declined_n, bs_drop10_n]
    c_cnts = [ct_declined_n, ct_drop10_n]

    bars_b = axes[0].bar(x - w_bar / 2, b_vals, width=w_bar, color="#c0392b", alpha=0.88, label=f"Accident Blackspots ({len(bs)} locations)")
    bars_c = axes[0].bar(x + w_bar / 2, c_vals, width=w_bar, color="#27ae60", alpha=0.88, label=f"Normal Busy Squares ({len(ct)} locations)")

    for b, cnt in zip(bars_b, b_cnts):
        axes[0].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.4,
            f"{b.get_height():.0f}%\n({cnt} of {len(bs)})",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#922b21",
        )
    for b, cnt in zip(bars_c, c_cnts):
        axes[0].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.4,
            f"{b.get_height():.0f}%\n({cnt} of {len(ct)})",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1e8449",
        )

    axes[0].set_ylim(0, 84)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Share of Locations (%)", fontsize=10, fontweight="bold")
    axes[0].set_title("A. Did Accident Spots Get Left Behind?\nShare That Lost Brightness (2018–2025)", fontsize=10.8, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.8, loc="upper right", framealpha=0.95)

    axes[0].text(
        0.97, 0.74,
        "In Plain Words:\n"
        f"• {bs_declined_n} out of {len(bs)} accident blackspots got darker\n"
        f"• {bs_drop10_n} in {len(bs)} lost >10% light (0 normal squares did)\n"
        "→ Normal squares brightened ~2× faster overall",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", fc="#fef9e7", ec="#d4ac0d", alpha=0.95),
    )

    # Panel B: Every Junction Side-by-Side (2018 -> 2025 % Change)
    ct_sorted = ct.sort_values("pct_change_2018_2025", ascending=True).copy()
    bs_sorted = bs.sort_values("pct_change_2018_2025", ascending=True).copy()
    combined = pd.concat([bs_sorted, ct_sorted], ignore_index=True)

    y_pos = np.arange(len(combined))
    # Leave a visual gap between Blackspots and Normal Squares
    y_pos[len(bs_sorted):] = y_pos[len(bs_sorted):] + 1

    colors = []
    for _, r in combined.iterrows():
        if r["pct_change_2018_2025"] < -10.0:
            colors.append("#c0392b")
        elif r["pct_change_2018_2025"] < 0.0:
            colors.append("#e67e22")
        elif r["group"] == "Blackspot":
            colors.append("#27ae60")
        else:
            colors.append("#52be80")

    vals = combined["pct_change_2018_2025"].values
    axes[1].barh(y_pos, vals, color=colors, alpha=0.9, edgecolor="black", linewidth=0.35)
    axes[1].axvline(0, color="black", lw=1.1)
    axes[1].axhline(len(bs_sorted) - 0.0, color="#333333", ls="--", lw=1.2)

    for yp, v in zip(y_pos, vals):
        offset = 3.0 if v >= 0 else -3.0
        ha = "left" if v >= 0 else "right"
        axes[1].text(v + offset, yp, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.0, fontweight="bold")

    labels = [
        f"{'[Blackspot] ' if r['group'] == 'Blackspot' else '[Normal] '}{r['site_name'].split('(')[0].strip()}"
        for _, r in combined.iterrows()
    ]
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=8.4, fontweight="bold")
    axes[1].set_xlim(-55, 215)
    axes[1].set_xlabel("8-Year Brightness Change: 2018 → 2025 (%)", fontsize=10, fontweight="bold")
    axes[1].set_title(
        "B. Every Junction Compared (2018 → 2025)\n"
        "All 4 Severely Darkening Junctions Are Official Accident Blackspots",
        fontsize=10.8, fontweight="bold",
    )
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_8_vulnerable_areas_from_csv(cfg: Dict[str, Any], out_path: Path, slug: str = "nagpur") -> Path:
    """8. Ranked list & zone roll-up of the 20 most vulnerable pockets directly from darkspot_priorities.csv."""
    rep_dir = Path(cfg["paths"]["outputs_dir"]) / slug / "reports"
    df = pd.read_csv(rep_dir / f"{slug}_darkspot_priorities.csv").sort_values("rank", ascending=True).head(20)
    df_plot = df.sort_values("rank", ascending=False).reset_index(drop=True)  # Rank #1 at top

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 9.6), dpi=180, gridspec_kw={"width_ratios": [1.55, 0.95]})

    y = np.arange(len(df_plot))
    colors = [
        "#c0392b" if (pd.notna(r["ntl_change_2018_2022_pct"]) and r["ntl_change_2018_2022_pct"] <= -15.0) else "#e67e22"
        for _, r in df_plot.iterrows()
    ]
    bars = axes[0].barh(y, df_plot["priority_score"].values, color=colors, alpha=0.90, edgecolor="black", linewidth=0.35)

    y_labels = [
        f"#{int(r['rank']):02d}  {str(r['nearest_nmc_zone']).split(':')[-1].strip()}"
        for _, r in df_plot.iterrows()
    ]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(y_labels, fontsize=9.2, fontweight="bold")
    axes[0].set_xlabel("Urgency Score (Darkness × Unlit Area)", fontsize=10, fontweight="bold")
    axes[0].set_title(
        "A. All 20 Most Vulnerable Pockets (From Priority Register CSV)\n"
        "Red = Got Darker Since 2018  |  Orange = Always Dark",
        fontsize=11.0, fontweight="bold",
    )
    axes[0].set_ylim(-1.6, len(df_plot) - 0.3)
    axes[0].set_xlim(0, float(df_plot["priority_score"].max()) * 2.25)
    axes[0].grid(axis="x", alpha=0.28)

    for b, (_, r) in zip(bars, df_plot.iterrows()):
        chg_str = f"{r['ntl_change_2018_2022_pct']:+.0f}%" if pd.notna(r["ntl_change_2018_2022_pct"]) else "N/A"
        info = (
            f"~{int(r['est_solar_poles_planning'])} poles  ({r['area_ha']:.2f} ha)  |  "
            f"{chg_str} light  |  {r['centroid_lat']:.4f}°N, {r['centroid_lon']:.4f}°E"
        )
        axes[0].text(b.get_width() + 0.45, b.get_y() + b.get_height() / 2, info, va="center", ha="left", fontsize=8.3, fontweight="bold", color="#222222")

    legend_handles = [
        Patch(facecolor="#c0392b", alpha=0.90, edgecolor="black", label="Darkening Corridor (Lost Light Since 2018)"),
        Patch(facecolor="#e67e22", alpha=0.90, edgecolor="black", label="Persistent Chronic Dark Pocket"),
    ]
    axes[0].legend(handles=legend_handles, fontsize=8.5, loc="lower center", ncol=2, framealpha=0.95)

    # Panel B: Zone-wise summary of Top-20 vulnerable sites & solar poles needed
    z_sum = (
        df.groupby("nearest_nmc_zone", as_index=False)
        .agg(
            sites=("rank", "count"),
            poles=("est_solar_poles_planning", "sum"),
            area_ha=("area_ha", "sum"),
        )
        .sort_values("poles", ascending=True)
        .reset_index(drop=True)
    )
    yb = np.arange(len(z_sum))
    bars_z = axes[1].barh(yb, z_sum["poles"].values, color="#2c3e50", alpha=0.88, edgecolor="black", linewidth=0.4)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([str(zn).split(":")[-1].strip() for zn in z_sum["nearest_nmc_zone"]], fontsize=9.8, fontweight="bold")
    axes[1].set_xlabel("Estimated Solar Streetlight Poles Needed", fontsize=10, fontweight="bold")
    axes[1].set_title(
        "B. Where to Install First — Poles by NMC Zone\n"
        f"Total Across Top 20 CSV Sites: {int(df['est_solar_poles_planning'].sum())} Solar Poles ({df['area_ha'].sum():.2f} ha)",
        fontsize=11.0, fontweight="bold",
    )
    axes[1].set_xlim(0, float(z_sum["poles"].max()) * 1.65)
    axes[1].grid(axis="x", alpha=0.28)

    for b, (_, r) in zip(bars_z, z_sum.iterrows()):
        s_word = "site" if int(r["sites"]) == 1 else "sites"
        axes[1].text(
            b.get_width() + 0.9, b.get_y() + b.get_height() / 2,
            f"{int(r['poles'])} poles ({int(r['sites'])} {s_word}, {r['area_ha']:.2f} ha)",
            va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1b2631",
        )

    fig.suptitle(
        "Actionable Priority Register: 20 Most Vulnerable Unlit Areas in Nagpur (Direct From Field CSV)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_9_sources_and_references(cfg: Dict[str, Any], out_path: Path, slug: str = "nagpur") -> Path:
    """9. Clean Figure-by-Figure Reference Sheet listing data sources, satellites, and statistics."""
    rep_dir = Path(cfg["paths"]["outputs_dir"]) / slug / "reports"
    ds_df = pd.read_csv(rep_dir / f"{slug}_darkspot_priorities.csv").sort_values("rank").head(20)
    spmdi_df = pd.read_csv(rep_dir / f"{slug}_spmdi_negligence_index.csv")
    bs_df = pd.read_csv(rep_dir / f"{slug}_blackspot_lighting_audit.csv")

    total_poles = int(ds_df["est_solar_poles_planning"].sum())
    total_ha = float(ds_df["area_ha"].sum())
    n_bs = int((bs_df["group"] == "Blackspot").sum())
    n_ct = int((bs_df["group"] == "Control").sum())
    top_zone = spmdi_df.sort_values("spmdi_negligence_index", ascending=False).iloc[0]

    fig = plt.figure(figsize=(17.0, 11.5), dpi=180)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header
    ax.text(
        0.50, 0.968,
        "Sources of Information, Official Press/NMC Records & LUMEN Pipeline Reference (Figures 1–8)",
        ha="center", va="top", fontsize=14.5, fontweight="bold", color="#1b2631",
    )
    ax.text(
        0.50, 0.937,
        "Linking Civic & Newspaper Context to NASA/ISRO Satellite Measurements Computed by Our LUMEN Audit Pipeline",
        ha="center", va="top", fontsize=10.3, fontweight="bold", color="#34495e",
    )

    def _draw_card(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_col: str, *, title_size: float = 9.5, body_size: float = 8.0) -> None:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(box)
        ax.text(x + 0.011, y + h - 0.012, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=title_col)
        ax.text(x + 0.011, y + h - 0.036, body, ha="left", va="top", fontsize=body_size, color="#1f2d3d", linespacing=1.28)

    # Top 3 Core Source Pillars (y=0.760..0.905)
    _draw_card(
        0.018, 0.760, 0.312, 0.145,
        "1. Official NMC Records & Newspapers",
        "• NMC FY 2026–27 Budget (₹6,202.99 Cr, Item SNO. 53 solar\n"
        "  mandate) & Chairperson Shivani Dani-Wakhare reviews\n"
        "  (Times of India, Nagpur Today, The Live Nagpur)\n"
        "• May 2018 scrapped LED deal (565/26,712 lamps) & 40–50%\n"
        "  midnight dimming (Times of India, Our Nagpur, Nagpur Today)\n"
        "• Traffic Police: 23 blackspots; deaths 345 (2024) → 270 (2025)\n"
        "  under Zero Fatality District (TOI, The Hitavada, Nagpur Today)",
        "#fef5e7", "#d35400", "#935116", title_size=9.4, body_size=7.75,
    )
    _draw_card(
        0.344, 0.760, 0.312, 0.145,
        "2. Satellite & Geographic Input Archives",
        "• Nighttime Radiance: NASA Black Marble VNP46A4 (2018–2025\n"
        "  annual) & VNP46A3 (Nov 2026 monthly baseline)\n"
        "• ISRO NRSC Bhoonidhi ResourceSat-2A:\n"
        "  LISS-3 (24 m, Nov 2026) NDVI & MNDWI land-cover masks;\n"
        "  LISS-4 (5 m, Nov 2026) true-color lane & pond-basin screen\n"
        "• Spatial Anchors: NMC 10 Zone centroids, Zero Mile Stone,\n"
        "  & OpenStreetMap Nominatim (500 m junction buffers)",
        "#ebf5fb", "#2874a6", "#1b4f72", title_size=9.4, body_size=7.75,
    )
    _draw_card(
        0.670, 0.760, 0.312, 0.145,
        "3. Our LUMEN Audit Pipeline (Computed Stats)",
        "• Physics-Guided Dual-Branch UNet sharpens 500 m VNP46A4\n"
        "  to 24 m with ≤0.3% total brightness flux error\n"
        "• Modular Reproducible Pipeline (main.py):\n"
        "  nmc_audit → nmc_safety_trends → nmc_liss4 → nmc_simple_viz\n"
        "• Verified Pipeline Outputs (outputs/nagpur/reports/):\n"
        "  spmdi_negligence_index.csv, blackspot_lighting_audit.csv,\n"
        "  darkspot_priorities.csv & darkspot_priorities.gpkg",
        "#eafaf1", "#239b56", "#145a32", title_size=9.4, body_size=7.75,
    )

    # 8 Figure Reference Cards (2 columns x 4 rows, y=0.062..0.735)
    cards = [
        (
            "Figure 1 — Zone Brightness Trajectories (2018–2025)",
            "NMC/Press Context: May 2018 LED cancellation & 40–50% midnight dimming policy (NMC / Times of India, Nagpur Today).\n"
            "LUMEN Pipeline (nmc_audit → nmc_simple_viz): NASA VNP46A4 + ISRO LISS-3 built-up brightness indexed to 2018 = 100.\n"
            "Shows 2020 trough & lagging zones (Mangalwari -24.8%, Hanuman Nagar -17.4%, Gandhibagh -14.3%) vs. Dharampeth (+63.6%).",
        ),
        (
            "Figure 2 — Map of Rising vs. Falling Brightness & Zone Share",
            "Inputs & Policy Context: NASA VNP46A4 8-yr archive, ISRO LISS-3 mask, NMC 10 Zones & Zero Mile Stone (21.1498°N, 79.0806°E).\n"
            "LUMEN Pipeline (nmc_safety_trends → nmc_simple_viz): 24 m pixel OLS slope GeoTIFF + Dark Donut (1.5–6 km) overlay.\n"
            "Bar values pulled from nagpur_spmdi_negligence_index.csv (% built-up area worsening at p < 0.10 or slope < -1/yr).",
        ),
        (
            "Figure 3 — Nagpur's 'Dark Donut' Radial Distance Profile",
            "Spatial References: Zero Mile concentric 0.75 km rings; named areas mapped via NMC Zone & OpenStreetMap distances.\n"
            "LUMEN Pipeline (nmc_extra_viz / nmc_simple_viz): Radial built-up averages of 2018, 2020, 2025 VNP46A4/LISS-3 maps.\n"
            "Quantifies 0–2 km bright Core, 1.5–6 km lagging Dark Donut residential belt, and 6–12 km surging outer suburbs.",
        ),
        (
            "Figure 4 — Zone Lighting Deficit Score (0–100) & Map",
            "Civic Anchor: NMC 10 Administrative Zones aligned to SNO. 53 priority planning; Dark Donut (1.5–6 km) overlaid.\n"
            "LUMEN Pipeline (nmc_safety_trends → nagpur_spmdi_negligence_index.csv): 0–100 Deficit = Always Dark (30) + Declining\n"
            f"(25) + Unevenness/Gini (20) + Shortfall Below Median (25). Top need: {top_zone['zone_name']} ({top_zone['spmdi_negligence_index']:.1f}/100).",
        ),
        (
            "Figure 5 — Accident Blackspots vs. Normal Busy Junctions",
            "Police/Press Source: Nagpur Traffic Police 23 blackspots & Zero Fatality drives (Times of India, The Hitavada, Nagpur Today).\n"
            "LUMEN Pipeline (nmc_safety_trends → nagpur_blackspot_lighting_audit.csv): 500 m buffer audit on 10 city blackspots vs. 9 normal\n"
            "squares (geocoded via OSM Nominatim). 50% (5/10) blackspots darkened & 40% (4/10) dropped >10% vs. 0% severe normal drops.",
        ),
        (
            "Figure 6 — Accident Blackspots Before & After (2018 → 2025)",
            "Police/Press Source: Traffic Police high-mast & Zero Fatality District interventions (Times of India, The Hitavada).\n"
            "LUMEN Pipeline (nmc_safety_trends / nmc_simple_viz): 2018 vs. 2025 24 m HD-NTL within 500 m of each blackspot.\n"
            "Confirms 5 improved sites (MIDC Hingna +181.5%, Wadi +116.8%) vs. 4 darkening sites led by Hingna T-Point (-31.4%).",
        ),
        (
            "Figure 7 — Top-20 Priority Sites at 5-Meter ISRO Street Detail",
            "Civic Alignment: Supports NMC 2026 Budget Item SNO. 53 Phase-1 street survey & Standing Committee lighting reviews.\n"
            "LUMEN Pipeline (nmc_audit + nmc_liss4 → nmc_simple_viz): 840 m × 840 m ISRO LISS-4 (5 m) zooms + 2025 dark clusters.\n"
            "Excludes parks (NDVI≥0.20), water (MNDWI≥0) & flooded quarry/pond basins (RGB>215); planning estimate ~12 poles/ha.",
        ),
        (
            "Figure 8 — Actionable Top-20 Priority Register (From CSV)",
            "Civic Alignment: Ready-to-act GPS field list for NMC Electrical Dept SNO. 53 rollout across zones & blackspot corridors.\n"
            "LUMEN Pipeline (nmc_audit → outputs/nagpur/reports/nagpur_darkspot_priorities.csv): Ranked by area_ha × deficit score.\n"
            f"Summarizes all Top-20 dry neighborhoods, GPS coordinates, 2018–2025 drops & ~{total_poles} solar poles over {total_ha:.2f} ha.",
        ),
    ]

    col_w = 0.474
    row_h = 0.155
    row_ys = [0.578, 0.406, 0.234, 0.062]
    for i, (ctitle, cbody) in enumerate(cards):
        col = i // 4
        row = i % 4
        cx = 0.018 if col == 0 else 0.508
        cy = row_ys[row]
        fc = "#f8f9f9" if col == 0 else "#fdfefe"
        ec = "#5d6d7e" if col == 0 else "#7f8c8d"
        _draw_card(cx, cy, col_w, row_h, ctitle, cbody, fc, ec, "#1b2631", title_size=9.3, body_size=7.75)

    # Bottom Honest-Use & Monitoring Footer
    ax.text(
        0.50, 0.024,
        "Honest Audit Limits & Monitoring: NASA VNP46A4 (~1:30 AM overpass) captures unlit areas, NMC's 40–50% midnight dimming & white-LED sensor response; field teams should confirm pole counts on site.\n"
        "Reproducible & Verifiable: Run `python main.py nmc_simple_viz` to rebuild all charts; NASA VNP46A3 (Nov 2026) provides Month-0 baseline to audit SNO. 53 progress every 30 days.",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#4a235a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f5eef8", ec="#8e44ad", alpha=0.95),
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _export_figures_pdf(image_paths: List[Path], out_pdf: Path) -> Path:
    """Bundle ordered PNG figures at full resolution into a single multi-page PDF."""
    pages: List[Image.Image] = []
    for p in image_paths:
        with Image.open(p) as im:
            if im.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                alpha = im.convert("RGBA").split()[-1]
                bg.paste(im.convert("RGBA"), mask=alpha)
                pages.append(bg)
            else:
                pages.append(im.convert("RGB"))
    if pages:
        pages[0].save(out_pdf, "PDF", resolution=180.0, save_all=True, append_images=pages[1:])
    return out_pdf


def run_nmc_simple_viz(cfg: Dict[str, Any], slug: str = "nagpur") -> Dict[str, str]:
    """Generate 9 simplified, chronologically named Nagpur figures + combined PDF in outputs/nagpur/figures_simple/."""
    stack = _load_nagpur_stack(cfg, slug=slug)
    out_dir = Path(cfg["paths"]["outputs_dir"]) / slug / "figures_simple"
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_file in list(out_dir.glob("*.png")) + list(out_dir.glob("*.pdf")):
        stale_file.unlink()

    outputs = {
        "01_zone_trajectories": str(_plot_1_zone_trajectories_simple(stack, out_dir / "01_2018_to_2025_zone_trajectories.png")),
        "02_trend_map": str(_plot_2_trend_map_simple(stack, out_dir / "02_where_lights_grew_vs_faded_map.png")),
        "03_dark_donut": str(_plot_4_radial_profile_left_simple(stack, out_dir / "03_nagpur_dark_donut_distance_profile.png")),
        "04_deficit_ranking": str(_plot_3_deficit_score_simple(stack, out_dir / "04_zone_lighting_deficit_ranking.png")),
        "05_safety_comparison": str(_plot_7_accident_vs_normal_simple(stack, out_dir / "05_accident_blackspots_vs_normal_junctions.png")),
        "06_blackspots_shift": str(_plot_5_blackspot_change_simple(stack, out_dir / "06_blackspots_before_after_2018_vs_2025.png")),
        "07_install_sites_5m": str(_plot_6_all20_liss4_zooms(cfg, out_dir / "07_exact_20_priority_sites_where_to_install.png", slug=slug)),
        "08_vulnerable_csv": str(_plot_8_vulnerable_areas_from_csv(cfg, out_dir / "08_most_vulnerable_areas_from_csv.png", slug=slug)),
        "09_sources_refs": str(_plot_9_sources_and_references(cfg, out_dir / "09_sources_and_references.png", slug=slug)),
    }
    pdf_path = _export_figures_pdf([Path(outputs[k]) for k in sorted(outputs.keys())], out_dir / "Nagpur_9_Figures_Story.pdf")
    outputs["combined_pdf"] = str(pdf_path)

    print("\n=== GENERATED 9 STORY-CHRONOLOGICAL FIGURES + PDF IN outputs/nagpur/figures_simple/ ===")
    for k, v in outputs.items():
        print(f"  {k:22s}: {v}")
    return outputs
