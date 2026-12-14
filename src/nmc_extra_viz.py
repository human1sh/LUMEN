from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from src.nmc_audit import NMC_ZONES

# Nagpur Zero Mile Stone (geographic center of India & Nagpur city core)
ZERO_MILE_LAT = 21.1498
ZERO_MILE_LON = 79.0806


def _load_nagpur_stack(cfg: Dict[str, Any], slug: str = "nagpur") -> Dict[str, Any]:
    city_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = city_dir / "geotiffs"
    rep_dir = city_dir / "reports"

    ntl_yearly: Dict[int, np.ndarray] = {}
    crs = None
    transform = None
    valid = None

    for yr in range(2018, 2027):
        p = geo_dir / f"{slug}_hd_ntl_24m_{yr}.tif"
        if p.exists():
            with rasterio.open(p) as s:
                arr = s.read(1).astype(np.float32)
                if crs is None:
                    crs, transform = s.crs, s.transform
                    valid = arr > -9000.0
                else:
                    valid &= arr > -9000.0
                ntl_yearly[yr] = np.where(arr > -9000.0, np.maximum(arr, 0.0), 0.0)

    with rasterio.open(geo_dir / f"{slug}_ndvi_24m.tif") as s:
        ndvi = s.read(1).astype(np.float32)
        valid &= ndvi > -9000.0
    with rasterio.open(geo_dir / f"{slug}_mndwi_24m.tif") as s:
        mndwi = s.read(1).astype(np.float32)
        valid &= mndwi > -9000.0

    return {
        "ntl_yearly": ntl_yearly,
        "years": sorted(ntl_yearly.keys()),
        "ndvi": ndvi,
        "mndwi": mndwi,
        "valid": valid,
        "crs": crs,
        "transform": transform,
        "fig_dir": city_dir / "figures",
        "rep_dir": rep_dir,
    }


def _plot_8year_filmstrip(stack: Dict[str, Any], out_path: Path) -> Path:
    """2x4 locked-scale annual 24 m HD-NTL filmstrip of Nagpur (2018-2025)."""
    years = stack["years"][:8]
    ntl = stack["ntl_yearly"]
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)

    latest = ntl[years[-1]]
    step = max(1, max(latest.shape) // 450)
    vmax = max(float(np.percentile(np.log1p(latest[valid]), 99.5)), 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2), dpi=180)
    prev_mean = None
    for ax, yr in zip(axes.ravel(), years):
        arr = ntl[yr]
        bmean = float(arr[built].mean())
        yoy = "" if prev_mean is None else f" ({100.0 * (bmean - prev_mean) / max(prev_mean, 1e-3):+.1f}% YoY)"
        prev_mean = bmean

        im = ax.imshow(
            np.log1p(np.where(valid[::step, ::step], arr[::step, ::step], 0.0)),
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
        )
        ax.set_title(f"{yr}\nBuilt-Up Mean: {bmean:.1f}{yoy}", fontsize=9.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    cbar_ax = fig.add_axes([0.92, 0.14, 0.014, 0.72])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("log(1 + 24 m HD-NTL Radiance)", fontsize=9.5, fontweight="bold")
    fig.suptitle(
        "Nagpur 8-Year Nightscape Time-Lapse (2018–2025) — Locked Radiance Scale\n"
        "ISRO ResourceSat-2A LISS-3 (24 m) × Pure NASA Black Marble Collection 002 (VNP46A4.002)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.03, wspace=0.06, hspace=0.18)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_zone_trajectories_and_lorenz(stack: Dict[str, Any], out_path: Path) -> Path:
    """Two-panel equity plot: (A) 10-Zone Normalized Trajectories (2018=100) | (B) Lorenz Curves."""
    years = stack["years"]
    ntl = stack["ntl_yearly"]
    valid = stack["valid"]
    built = valid & (stack["ndvi"] < 0.25) & (stack["mndwi"] < 0.0)
    crs, tf = stack["crs"], stack["transform"]
    h, w = valid.shape

    # Fast 4x Voronoi zone map
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    step = 4
    cc, rr = np.meshgrid(np.arange(0, w, step) + 2.0, np.arange(0, h, step) + 2.0)
    xx = tf.c + cc * tf.a
    yy = tf.f + rr * tf.e
    z_xy = [to_utm.transform(z["lon"], z["lat"]) for z in NMC_ZONES]
    dists = np.stack([(xx - zx) ** 2 + (yy - zy) ** 2 for zx, zy in z_xy], axis=0)
    zmap = np.repeat(np.repeat(np.argmin(dists, axis=0), step, axis=0), step, axis=1)[:h, :w]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=180)
    highlight_bad = {"Mangalwari": "#c0392b", "Gandhibagh": "#e74c3c", "Hanuman Nagar": "#d35400"}
    highlight_good = {"Dharampeth": "#1e8449", "Laxmi Nagar": "#28b463", "Satranjipura": "#2e86c1"}

    latest_yr = years[-1]
    lorenz_data: Dict[str, np.ndarray] = {}

    for idx, z in enumerate(NMC_ZONES):
        name = z["zone_name"]
        zb = (zmap == idx) & built
        if not zb.any():
            continue
        series = np.array([float(ntl[y][zb].mean()) for y in years])
        norm = 100.0 * series / max(series[0], 1e-3)
        lorenz_data[name] = ntl[latest_yr][zb]

        if name in highlight_bad:
            axes[0].plot(years, norm, marker="o", lw=2.6, color=highlight_bad[name], label=f"{name} ({norm[-1]-100:+.1f}%)", zorder=4)
        elif name in highlight_good:
            axes[0].plot(years, norm, marker="s", lw=2.3, color=highlight_good[name], label=f"{name} ({norm[-1]-100:+.1f}%)", zorder=3)
        else:
            axes[0].plot(years, norm, lw=1.2, color="#95a5a6", alpha=0.75, zorder=1)

    axes[0].axhline(100.0, color="black", ls="--", lw=1.0, alpha=0.6)
    axes[0].axvline(2020, color="#7f8c8d", ls=":", lw=1.0)
    axes[0].set_xticks(years)
    axes[0].set_xlabel("Year (NASA Black Marble VNP46A4.002)", fontsize=9.5)
    axes[0].set_ylabel("Normalized Built-Up Brightness Index (2018 = 100)", fontsize=9.5)
    axes[0].set_title("A. Divergence Across Nagpur's 10 NMC Zones (2018–2025)\nRed = Left Behind | Green/Blue = Growing | Gray = Other Zones", fontsize=10, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    # Panel B: Lorenz Curves of Streetlight Equality (2025)
    axes[1].plot([0, 100], [0, 100], color="black", ls="--", lw=1.2, label="Perfect Lighting Equality (Gini = 0.00)")
    for name, color in [
        ("Satranjipura", "#2e86c1"),
        ("Dharampeth", "#1e8449"),
        ("Mangalwari", "#d35400"),
        ("Gandhibagh", "#c0392b"),
    ]:
        if name not in lorenz_data:
            continue
        vals = np.sort(lorenz_data[name])
        cum_px = np.linspace(0.0, 100.0, len(vals))
        cum_rad = 100.0 * np.cumsum(vals) / max(vals.sum(), 1e-6)
        step_l = max(1, len(vals) // 500)
        gini = 1.0 - 2.0 * np.trapezoid(cum_rad[::step_l] / 100.0, cum_px[::step_l] / 100.0)
        axes[1].plot(cum_px[::step_l], cum_rad[::step_l], lw=2.4, color=color, label=f"{name} (Gini = {gini:.3f})")

    axes[1].set_xlabel("Cumulative % of Built-Up Area (Darkest → Brightest)", fontsize=9.5)
    axes[1].set_ylabel("Cumulative % of Total Nighttime Radiance (2025)", fontsize=9.5)
    axes[1].set_title("B. Streetlight Equity Lorenz Curves (2025)\nCurves Further Below Diagonal = Higher Lighting Inequality", fontsize=10, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_radial_profile(stack: Dict[str, Any], out_path: Path) -> Path:
    """Radial urban brightness profile from Nagpur's Zero Mile Stone (0 to 12 km)."""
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
            m18.append(np.nan)
            m20.append(np.nan)
            m25.append(np.nan)
        else:
            m18.append(float(ntl[2018][ring].mean()))
            m20.append(float(ntl[2020][ring].mean()))
            m25.append(float(ntl[2025][ring].mean()))
    m18, m20, m25 = np.array(m18), np.array(m20), np.array(m25)
    pct_chg = 100.0 * (m25 - m18) / np.maximum(m18, 1e-3)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=180)
    axes[0].plot(centers, m18, marker="o", lw=2.2, color="#7f8c8d", label="2018 (Pre-ESCO Baseline)")
    axes[0].plot(centers, m20, marker="s", lw=2.0, color="#2980b9", ls="--", label="2020 (COVID + Dimming Trough)")
    axes[0].plot(centers, m25, marker="^", lw=2.6, color="#d35400", label="2025 (Latest VNP46A4.002)")
    axes[0].fill_between(centers, m18, m25, where=(m25 >= m18), color="#f39c12", alpha=0.18, label="2018→2025 Net Gain")
    axes[0].fill_between(centers, m18, m25, where=(m25 < m18), color="#2980b9", alpha=0.22, label="2018→2025 Net Loss")
    axes[0].set_xlabel("Radial Distance from Nagpur Zero Mile Stone (km)", fontsize=9.5)
    axes[0].set_ylabel("Mean 24 m Built-Up HD-NTL Radiance", fontsize=9.5)
    axes[0].set_title("A. Core-to-Periphery Illumination Gradient (0–12 km)\nInner Core Stagnation vs. Outer-Ring Expansion", fontsize=10, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.3, loc="upper right")

    bar_colors = ["#c0392b" if v < 0 else "#27ae60" for v in pct_chg]
    axes[1].bar(centers, pct_chg, width=0.58, color=bar_colors, alpha=0.88, edgecolor="black", linewidth=0.4)
    axes[1].axhline(0, color="black", lw=1.0)
    axes[1].set_xlabel("Radial Distance from Nagpur Zero Mile Stone (km)", fontsize=9.5)
    axes[1].set_ylabel("8-Year Brightness Change: 2018 → 2025 (%)", fontsize=9.5)
    axes[1].set_title("B. Percentage Growth by Distance Ring (2018 → 2025)\nRed = Inner Core Darkening | Green = Outer Corridor Boom", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_phase1_roi_and_blackspot_dumbbells(stack: Dict[str, Any], out_path: Path) -> Path:
    """(A) Phase-1 Solar Dark-Spot Cumulative Priority Curve | (B) Blackspot 2018->2025 Dumbbell Chart."""
    rep_dir = stack["rep_dir"]
    ds_df = pd.read_csv(rep_dir / "nagpur_darkspot_priorities.csv").sort_values("rank")
    bs_df = pd.read_csv(rep_dir / "nagpur_blackspot_lighting_audit.csv")
    bs = bs_df[bs_df["group"] == "Blackspot"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=180)

    # Panel A: Phase-1 Cumulative Priority Area & Estimated Solar Poles
    ranks = ds_df["rank"].values
    cum_ha = np.cumsum(ds_df["area_ha"].values)
    cum_poles = np.cumsum(ds_df["est_solar_poles_planning"].values)
    ax_a = axes[0]
    ax_a.bar(ranks, ds_df["area_ha"].values, color="#2980b9", alpha=0.65, label="Individual Cluster Area (ha)")
    ax_a.set_xlabel("SNO. 53 Priority Cluster Rank (#1 = Highest Priority)", fontsize=9.5)
    ax_a.set_ylabel("Cluster Area (ha)", fontsize=9.5, color="#1f618d")
    ax_a.set_xticks(ranks)
    ax_a.grid(axis="y", alpha=0.25)

    ax_a2 = ax_a.twinx()
    ax_a2.plot(ranks, cum_poles, color="#d35400", marker="o", lw=2.4, label="Cumulative Est. Solar Poles")
    ax_a2.set_ylabel("Cumulative Planning-Est. Solar Poles (~12/ha)", fontsize=9.5, color="#ba4a00")
    for k in (5, 10, 20):
        if k <= len(ranks):
            ax_a2.annotate(
                f"Top {k}: {cum_ha[k-1]:.1f} ha\n(~{int(cum_poles[k-1])} poles)",
                (k, cum_poles[k - 1]),
                xytext=(-42 if k == 20 else -12, 10),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                color="#935116",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fef5e7", ec="#d35400", alpha=0.9),
            )
    ax_a.set_title("A. SNO. 53 Phase-1 Solar Rollout Scaling Curve\nCumulative Under-Lit Area & Pole Scoping Across Top-20 Clusters", fontsize=10, fontweight="bold")

    # Panel B: 2018 -> 2025 Dumbbell Chart for Official Nagpur Traffic Police Blackspots
    col18 = "mean_hd_ntl_2018"
    col25 = "mean_hd_ntl_2025"
    chg_col = "pct_change_2018_2025"
    bs = bs.sort_values(chg_col, ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(bs))

    for i, row in bs.iterrows():
        v18, v25, chg = row[col18], row[col25], row[chg_col]
        col = "#c0392b" if chg < -5.0 else ("#27ae60" if chg > 5.0 else "#7f8c8d")
        axes[1].plot([v18, v25], [i, i], color=col, lw=2.8, alpha=0.85, zorder=2)
        axes[1].scatter([v18], [i], color="#5d6d7e", s=55, zorder=3, label="2018" if i == 0 else "")
        axes[1].scatter([v25], [i], color=col, s=75, edgecolors="black", zorder=4, label="2025 (Red=Darkened, Green=Brightened)" if i == 0 else "")
        xpos = max(v18, v25) + 25
        axes[1].text(xpos, i, f"{chg:+.1f}%", va="center", fontsize=8.2, fontweight="bold", color=col)

    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([n.split("(")[0].strip() for n in bs["site_name"]], fontsize=8.8)
    axes[1].set_xlim(0, max(bs[col18].max(), bs[col25].max()) * 1.18)
    axes[1].set_xlabel("500 m Buffer Mean 24 m HD-NTL Radiance", fontsize=9.5)
    axes[1].set_title("B. Official Accident Blackspots: 2018 → 2025 Lighting Shift\nRed = Still Darkening (Urgent Solar High-Mast) | Green = Remediated", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_nmc_extra_viz(cfg: Dict[str, Any], slug: str = "nagpur") -> Dict[str, str]:
    """Generate 4 additional high-impact analytical figures for Nagpur SNO. 53 Solar Streetlights."""
    stack = _load_nagpur_stack(cfg, slug=slug)
    fig_dir = stack["fig_dir"]
    outputs = {
        "filmstrip_8yr": str(_plot_8year_filmstrip(stack, fig_dir / f"{slug}_8year_filmstrip_2018_2025.png")),
        "zone_trajectories_lorenz": str(_plot_zone_trajectories_and_lorenz(stack, fig_dir / f"{slug}_zone_trajectories_2018_2025.png")),
        "radial_profile": str(_plot_radial_profile(stack, fig_dir / f"{slug}_radial_urban_profile.png")),
        "phase1_roi_blackspots": str(_plot_phase1_roi_and_blackspot_dumbbells(stack, fig_dir / f"{slug}_phase1_solar_investment_curve.png")),
    }
    print("\n=== GENERATED 4 EXTRA ANALYTICAL FIGURES ===")
    for k, v in outputs.items():
        print(f"  {k:26s}: {v}")
    return outputs
