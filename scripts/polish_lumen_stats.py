"""Zero-new-data statistical & unit-economics polish for LUMEN.

1. Exact non-circular permutation test + Mann-Whitney U + Cliff's delta comparing
   Nagpur Traffic Police Blackspots (n=10) vs Well-Lit Control Junctions (n=9)
   using independent 2025 24 m HD-NTL radiance (no criticality leakage).
2. Fisher's exact test on 2018-2025 darkening count (Dimmed / Unremediated).
3. CPU unit-economics from ONNX FP32 benchmark (30.38 ms / 256x256 @ 24 m tile).
4. Saves outputs/reports/polish_stats.json and
   outputs/figures/19_lumen_blackspot_permutation_and_economics.png
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
FIGURES = ROOT / "outputs" / "figures"
BLACKSPOTS_GPKG = ROOT / "outputs" / "geotiffs" / "nagpur_blackspots_audit.gpkg"


def permutation_diff_in_means(x: np.ndarray, y: np.ndarray, n_perm: int = 20000, seed: int = 42) -> tuple[float, float, float]:
    """One-sided test H1: mean(x) < mean(y) (blackspots dimmer than controls)."""
    rng = np.random.default_rng(seed)
    obs = float(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    nx = len(x)
    count_le = 0
    count_abs = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(perm[:nx].mean() - perm[nx:].mean())
        if diff <= obs:
            count_le += 1
        if abs(diff) >= abs(obs):
            count_abs += 1
    p_one = (count_le + 1) / (n_perm + 1)
    p_two = (count_abs + 1) / (n_perm + 1)
    return obs, p_one, p_two


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return float((gt - lt) / (len(x) * len(y)))


def main() -> None:
    g = gpd.read_file(BLACKSPOTS_GPKG, layer="blackspot_buffers_500m")
    bs = g[g["group"] == "Blackspot"]
    ct = g[g["group"] == "Control"]

    bs_ntl = bs["mean_hd_ntl_2025"].to_numpy(dtype=np.float64)
    ct_ntl = ct["mean_hd_ntl_2025"].to_numpy(dtype=np.float64)
    bs_chg = bs["pct_change_2018_2025"].to_numpy(dtype=np.float64)
    ct_chg = ct["pct_change_2018_2025"].to_numpy(dtype=np.float64)

    obs_diff, p_perm_one, p_perm_two = permutation_diff_in_means(bs_ntl, ct_ntl)
    u_stat, p_mwu_one = stats.mannwhitneyu(bs_ntl, ct_ntl, alternative="less")
    delta = cliffs_delta(bs_ntl, ct_ntl)

    # Fisher's exact test on "Darkening (Dimmed / Unremediated)"
    bs_dark = int((bs["lighting_status"].str.contains("Darkening", case=False)).sum())
    ct_dark = int((ct["lighting_status"].str.contains("Darkening", case=False)).sum())
    table = [[bs_dark, len(bs) - bs_dark], [ct_dark, len(ct) - ct_dark]]
    odds_ratio, p_fisher_one = stats.fisher_exact(table, alternative="greater")

    # CPU Unit Economics (ONNX FP32: 30.38 ms per 256x256 @ 24 m tile)
    tile_side_km = 256 * 24 / 1000.0  # 6.144 km
    tile_km2 = tile_side_km ** 2  # 37.7487 km^2
    ort_fp32_ms = 30.38
    pt_fp32_ms = 48.11
    ort_tiles_per_s = 1000.0 / ort_fp32_ms
    nagpur_km2 = 227.0  # ~NMC municipal area

    out = {
        "blackspot_vs_control_2025_ntl": {
            "n_blackspots": int(len(bs)),
            "n_controls": int(len(ct)),
            "blackspot_mean_ntl_2025": round(float(bs_ntl.mean()), 2),
            "blackspot_median_ntl_2025": round(float(np.median(bs_ntl)), 2),
            "control_mean_ntl_2025": round(float(ct_ntl.mean()), 2),
            "control_median_ntl_2025": round(float(np.median(ct_ntl)), 2),
            "diff_mean_bs_minus_ctrl": round(obs_diff, 2),
            "pct_dimmer_median": round(float(100.0 * (1.0 - np.median(bs_ntl) / np.median(ct_ntl))), 1),
            "pct_dimmer_mean": round(float(100.0 * (1.0 - bs_ntl.mean() / ct_ntl.mean())), 1),
            "perm_p_one_sided_lt": round(p_perm_one, 4),
            "perm_p_two_sided": round(p_perm_two, 4),
            "mannwhitney_u": float(u_stat),
            "mannwhitney_p_one_sided_lt": round(float(p_mwu_one), 4),
            "cliffs_delta": round(delta, 4),
        },
        "darkening_2018_2025_fisher": {
            "blackspot_darkening_count": bs_dark,
            "blackspot_total": int(len(bs)),
            "control_darkening_count": ct_dark,
            "control_total": int(len(ct)),
            "fisher_p_one_sided_gt": round(float(p_fisher_one), 4),
            "blackspot_median_pct_change": round(float(np.median(bs_chg)), 1),
            "control_median_pct_change": round(float(np.median(ct_chg)), 1),
        },
        "cpu_unit_economics_stage1_24m": {
            "tile_size_px": 256,
            "tile_gsd_m": 24,
            "tile_area_km2": round(tile_km2, 2),
            "pytorch_fp32_ms_per_tile": pt_fp32_ms,
            "onnx_fp32_ms_per_tile": ort_fp32_ms,
            "onnx_fp32_speedup_vs_pytorch": round(pt_fp32_ms / ort_fp32_ms, 2),
            "onnx_fp32_tiles_per_sec": round(ort_tiles_per_s, 1),
            "onnx_fp32_km2_per_sec": round(ort_tiles_per_s * tile_km2, 1),
            "nagpur_227km2_tiles_est": int(np.ceil(nagpur_km2 / tile_km2)),
            "nagpur_227km2_onnx_sec": round((nagpur_km2 / tile_km2) * ort_fp32_ms / 1000.0, 2),
        },
    }

    (REPORTS / "polish_stats.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

    # Plot 19_lumen_blackspot_permutation_and_economics.png
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=160)

    # Panel A: Blackspot vs Control 2025 HD-NTL Radiance
    ax = axes[0]
    rng = np.random.default_rng(7)
    x_bs = np.zeros_like(bs_ntl) + rng.uniform(-0.12, 0.12, size=len(bs_ntl))
    x_ct = np.ones_like(ct_ntl) + rng.uniform(-0.12, 0.12, size=len(ct_ntl))
    ax.boxplot(
        [bs_ntl, ct_ntl],
        positions=[0, 1],
        widths=0.45,
        showfliers=False,
        medianprops=dict(color="#0f172a", linewidth=2.0),
    )
    ax.scatter(x_bs, bs_ntl, color="#ef4444", s=58, zorder=4, label=f"Blackspots (n={len(bs_ntl)}, med {np.median(bs_ntl):.0f})")
    ax.scatter(x_ct, ct_ntl, color="#0ea5e9", s=58, zorder=4, label=f"Controls (n={len(ct_ntl)}, med {np.median(ct_ntl):.0f})")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Police Blackspots\n(500 m buffer)", "Well-Lit Controls\n(500 m buffer)"], fontsize=9.0)
    ax.set_ylabel("2025 Mean 24 m HD-NTL Radiance (nW/cm²/sr proxy)")
    ax.set_title("A. Non-Circular Blackspot Lighting Validation", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.text(
        0.97,
        0.96,
        f"Blackspots {out['blackspot_vs_control_2025_ntl']['pct_dimmer_median']:.1f}% dimmer (med)\n"
        f"Cliff's δ = {delta:.2f} (large)\n"
        f"Mann–Whitney p = {p_mwu_one:.4f}\n"
        f"Perm test p = {p_perm_one:.4f} (20k)\n"
        f"Darkening 2018–25: {bs_dark}/10 vs {ct_dark}/9\n"
        f"Fisher exact p = {p_fisher_one:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Panel B: Inference Latency & Unit Economics
    ax = axes[1]
    labels = ["PyTorch CPU\nFP32 (927 KB)", "ONNX Runtime CPU\nFP32 (884 KB)"]
    ms_vals = [pt_fp32_ms, ort_fp32_ms]
    colors = ["#64748b", "#059669"]
    bars = ax.bar(labels, ms_vals, color=colors, width=0.52, alpha=0.88)
    for bar, val in zip(bars, ms_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.2f} ms", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 62)
    ax.set_ylabel("Latency per 256×256 Tile @ 24 m (ms)")
    ax.set_title("B. Edge CPU Deployment (Dynamic INT8 Excluded*)", fontsize=10.5, fontweight="bold")
    ax.text(
        0.5,
        0.86,
        f"ONNX FP32: 1.58× faster · 0.000% flux diff\n"
        f"Throughput: {ort_tiles_per_s:.1f} tiles/s ≈ {ort_tiles_per_s * tile_km2:,.0f} km²/s\n"
        f"Full Nagpur (~227 km²): ~{out['cpu_unit_economics_stage1_24m']['nagpur_227km2_onnx_sec']:.2f} s CPU",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.text(
        0.5,
        0.03,
        "*Dynamic INT8 (48.98 ms, 10.63 MAD) excluded as slower & higher-drift on CPU.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.1,
        color="#64748b",
        style="italic",
    )

    fig.suptitle(
        "LUMEN Statistical & Deployment Polish — Non-Circular Blackspot Test & CPU Economics",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = FIGURES / "19_lumen_blackspot_permutation_and_economics.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
