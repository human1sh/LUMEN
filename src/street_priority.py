from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio

from src.nmc_audit import nearest_nmc_zone
from src.nmc_safety_trends import NAGPUR_OFFICIAL_BLACKSPOTS
from src.road_isolation import NAGPUR_BBOX, fetch_osm_roads_nagpur


HIGHWAY_CLASS_WEIGHT: Dict[str, float] = {
    "motorway": 1.00,
    "trunk": 1.00,
    "primary": 0.85,
    "secondary": 0.70,
    "tertiary": 0.55,
    "residential": 0.35,
    "unclassified": 0.30,
}


def compute_graph_criticality(
    roads_utm: gpd.GeoDataFrame,
    *,
    blackspots: Optional[List[Dict[str, Any]]] = None,
    snap_m: float = 2.0,
    k_pivots: int = 220,
    seed: int = 42,
) -> np.ndarray:
    """
    Compute graph-theoretic road criticality in [0, 1] combining:
      - Approximate shortest-path betweenness centrality (weighted by length / road speed)
      - Intersection degree connectivity
      - Highway functional class weight
      - Proximity to Nagpur Traffic Police accident blackspots
    """
    n_edges = len(roads_utm)
    if n_edges == 0:
        return np.zeros(0, dtype=np.float32)

    bs_list = blackspots if blackspots is not None else NAGPUR_OFFICIAL_BLACKSPOTS
    crs = roads_utm.crs

    def _snap(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] / snap_m)), int(round(pt[1] / snap_m)))

    G = nx.Graph()
    edge_nodes: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    lengths = np.maximum(roads_utm.geometry.length.to_numpy(dtype=np.float64), 1.0)
    hw_series = (
        roads_utm["highway"].astype(str).tolist()
        if "highway" in roads_utm.columns
        else ["unclassified"] * n_edges
    )

    for idx, (geom, length_m, hw) in enumerate(zip(roads_utm.geometry, lengths, hw_series)):
        if geom is None or geom.is_empty:
            node = (idx, idx)
            edge_nodes.append((node, node))
            continue
        if geom.geom_type == "MultiLineString":
            coords = list(geom.geoms[0].coords)
        else:
            coords = list(geom.coords)
        u = _snap((coords[0][0], coords[0][1]))
        v = _snap((coords[-1][0], coords[-1][1]))
        cls_w = HIGHWAY_CLASS_WEIGHT.get(hw, 0.30)
        # Higher-class arterials have lower traversal cost so shortest paths trace the main network
        cost = float(length_m) / (0.5 + cls_w)
        if G.has_edge(u, v):
            if cost < G[u][v]["cost"]:
                G[u][v]["cost"] = cost
        else:
            G.add_edge(u, v, cost=cost)
        edge_nodes.append((u, v))

    k_use = min(k_pivots, G.number_of_nodes()) if G.number_of_nodes() > 2 else G.number_of_nodes()
    if G.number_of_nodes() > 2:
        bc = nx.betweenness_centrality(G, k=k_use, weight="cost", normalized=True, seed=seed)
    else:
        bc = {n: 0.0 for n in G.nodes()}

    deg = dict(G.degree())
    edge_bc = np.array([0.5 * (bc.get(u, 0.0) + bc.get(v, 0.0)) for u, v in edge_nodes], dtype=np.float64)
    edge_deg = np.array([deg.get(u, 1) + deg.get(v, 1) for u, v in edge_nodes], dtype=np.float64)

    bc_log = np.log1p(edge_bc * 1e4)
    bc_norm = bc_log / max(float(np.percentile(bc_log, 99.0)), 1e-6)
    bc_norm = np.clip(bc_norm, 0.0, 1.0)

    deg_norm = np.clip((edge_deg - 2.0) / max(float(np.percentile(edge_deg, 99.0) - 2.0), 1.0), 0.0, 1.0)
    cls_norm = np.array([HIGHWAY_CLASS_WEIGHT.get(hw, 0.30) for hw in hw_series], dtype=np.float64)

    # Blackspot proximity (exponential decay over 400 m)
    if bs_list and crs is not None:
        to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        bx, by = to_utm.transform([b["lon"] for b in bs_list], [b["lat"] for b in bs_list])
        bs_xy = np.column_stack([bx, by])
        mids = roads_utm.geometry.interpolate(0.5, normalized=True)
        mx = mids.x.to_numpy(dtype=np.float64)
        my = mids.y.to_numpy(dtype=np.float64)
        dists = np.sqrt((mx[:, None] - bs_xy[None, :, 0]) ** 2 + (my[:, None] - bs_xy[None, :, 1]) ** 2)
        min_d = dists.min(axis=1)
        bs_prox = np.exp(-min_d / 400.0)
    else:
        bs_prox = np.zeros(n_edges, dtype=np.float64)

    crit = 0.40 * bc_norm + 0.20 * deg_norm + 0.20 * cls_norm + 0.20 * bs_prox
    return np.clip(crit, 0.0, 1.0).astype(np.float32)


def _sample_raster_along_lines(
    roads_utm: gpd.GeoDataFrame,
    raster_arr: np.ndarray,
    transform: Any,
    n_pts: int = 7,
) -> np.ndarray:
    """Vectorized multi-point sampling of a 2D raster along LineStrings."""
    n_lines = len(roads_utm)
    if n_lines == 0:
        return np.zeros((0, n_pts), dtype=np.float32)

    h, w = raster_arr.shape
    fracs = np.linspace(0.05, 0.95, n_pts)
    xs_all = np.empty((n_lines, n_pts), dtype=np.float64)
    ys_all = np.empty((n_lines, n_pts), dtype=np.float64)

    for j, f in enumerate(fracs):
        pts = roads_utm.geometry.interpolate(float(f), normalized=True)
        xs_all[:, j] = pts.x.to_numpy(dtype=np.float64)
        ys_all[:, j] = pts.y.to_numpy(dtype=np.float64)

    cols, rows = ~transform @ (xs_all.ravel(), ys_all.ravel())
    ri = np.clip(np.round(rows).astype(int), 0, h - 1)
    ci = np.clip(np.round(cols).astype(int), 0, w - 1)
    vals = raster_arr[ri, ci].reshape(n_lines, n_pts).astype(np.float32)
    return vals


def score_street_segments(
    roads_wgs: gpd.GeoDataFrame,
    ntl_arr: np.ndarray,
    ntl_transform: Any,
    ntl_crs: Any,
    *,
    ndvi_arr: Optional[np.ndarray] = None,
    ndvi_transform: Optional[Any] = None,
    dark_thresh: float = 120.0,
    pole_spacing_m: float = 30.0,
) -> gpd.GeoDataFrame:
    """
    Score each road segment by 4.8 m illumination deficit, canopy occlusion,
    graph-theoretic criticality, NMC zone, and estimated solar poles needed.
    """
    roads_utm = roads_wgs.to_crs(ntl_crs) if roads_wgs.crs != ntl_crs else roads_wgs.copy()
    valid_geom = (~roads_utm.geometry.is_empty) & roads_utm.geometry.notna()
    roads_utm = roads_utm.loc[valid_geom].reset_index(drop=True)
    roads_wgs_clean = roads_utm.to_crs("EPSG:4326")

    ntl_samples = _sample_raster_along_lines(roads_utm, ntl_arr, ntl_transform, n_pts=7)
    ntl_clean = np.where(np.isfinite(ntl_samples) & (ntl_samples >= 0.0), ntl_samples, np.nan)
    mean_ntl = np.nan_to_num(np.nanmean(ntl_clean, axis=1), nan=0.0)
    min_ntl = np.nan_to_num(np.nanmin(ntl_clean, axis=1), nan=0.0)
    dark_frac = np.mean(np.nan_to_num(ntl_clean, nan=0.0) < dark_thresh, axis=1)

    if ndvi_arr is not None and ndvi_transform is not None:
        ndvi_samples = _sample_raster_along_lines(roads_utm, ndvi_arr, ndvi_transform, n_pts=7)
        canopy_frac = np.mean(np.where(np.isfinite(ndvi_samples), ndvi_samples > 0.45, False), axis=1)
    else:
        canopy_frac = np.zeros(len(roads_utm), dtype=np.float32)

    lengths_m = roads_utm.geometry.length.to_numpy(dtype=np.float64)
    crit = compute_graph_criticality(roads_utm)

    lit_ref = max(float(np.median(mean_ntl[mean_ntl > 0])) if np.any(mean_ntl > 0) else dark_thresh, dark_thresh)
    deficit = np.clip(1.0 - mean_ntl / lit_ref, 0.0, 1.0)
    priority = deficit * (0.45 + 0.55 * crit)
    est_poles = np.where(dark_frac > 0.15, np.maximum(1, np.round(lengths_m * dark_frac / pole_spacing_m)), 0).astype(int)

    mids_utm = roads_utm.geometry.interpolate(0.5, normalized=True)
    mids_wgs = gpd.GeoSeries(mids_utm, crs=ntl_crs).to_crs("EPSG:4326")
    mid_lats = mids_wgs.y.to_numpy(dtype=np.float64)
    mid_lons = mids_wgs.x.to_numpy(dtype=np.float64)
    zones = [nearest_nmc_zone(float(la), float(lo)) for la, lo in zip(mid_lats, mid_lons)]

    tiers = np.where(
        (priority >= 0.55) & (dark_frac >= 0.5),
        "Critical",
        np.where((priority >= 0.35) & (dark_frac >= 0.3), "High", np.where(dark_frac >= 0.2, "Moderate", "Lit")),
    )

    out = roads_wgs_clean.copy()
    out["name"] = out["name"].fillna("").astype(str) if "name" in out.columns else ""
    out["highway"] = out["highway"].fillna("unclassified").astype(str) if "highway" in out.columns else "unclassified"
    out["nmc_zone"] = zones
    out["length_m"] = np.round(lengths_m, 1)
    out["mid_lat"] = np.round(mid_lats, 6)
    out["mid_lon"] = np.round(mid_lons, 6)
    out["mean_ntl_4_8m"] = np.round(mean_ntl, 2)
    out["min_ntl_4_8m"] = np.round(min_ntl, 2)
    out["dark_frac"] = np.round(dark_frac, 3)
    out["canopy_occluded_frac"] = np.round(canopy_frac, 3)
    out["criticality_score"] = np.round(crit, 4)
    out["lighting_deficit"] = np.round(deficit, 4)
    out["priority_score"] = np.round(priority, 4)
    out["priority_tier"] = tiers
    out["est_solar_poles"] = est_poles
    out["gmaps_url"] = [f"https://maps.google.com/?q={la:.6f},{lo:.6f}" for la, lo in zip(mid_lats, mid_lons)]
    return out


def run_street_priority(
    cfg: Dict[str, Any],
    *,
    slug: str = "nagpur",
    roads_vector: Optional[str] = None,
    dark_thresh: float = 120.0,
) -> Dict[str, Any]:
    """
    Generate Nagpur street-level priority ranking, graph-theoretic criticality map,
    and QField mobile audit GeoPackage from Stage 2 (4.8 m) HD-NTL + OSM roads.
    """
    root = Path(cfg["project_root"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    geo_dir = out_dir / "geotiffs"
    fig_dir = out_dir / "figures"
    rep_dir = out_dir / "reports"
    proc_dir = root / "data" / "test" / slug / "processed"
    geo_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    hd_4_8m_path = geo_dir / f"{slug}_hd_ntl_4_8m.tif"
    if not hd_4_8m_path.exists():
        raise FileNotFoundError(f"Missing {hd_4_8m_path}. Run `python main.py liss4_fusion` first.")

    with rasterio.open(hd_4_8m_path) as sh:
        ntl_arr = sh.read(1).astype(np.float32)
        ntl_tf = sh.transform
        ntl_crs = sh.crs

    ndvi_5m_path = geo_dir / f"{slug}_liss4_ndvi_5_8m.tif"
    if ndvi_5m_path.exists():
        with rasterio.open(ndvi_5m_path) as sn:
            ndvi_arr = sn.read(1).astype(np.float32)
            ndvi_tf = sn.transform
    else:
        ndvi_arr, ndvi_tf = None, None

    if roads_vector:
        roads_wgs = gpd.read_file(roads_vector)
    else:
        roads_wgs = fetch_osm_roads_nagpur(NAGPUR_BBOX, proc_dir / f"{slug}_osm_roads.gpkg")

    scored = score_street_segments(
        roads_wgs,
        ntl_arr,
        ntl_tf,
        ntl_crs,
        ndvi_arr=ndvi_arr,
        ndvi_transform=ndvi_tf,
        dark_thresh=dark_thresh,
    )

    ranked_all = scored.sort_values(["priority_score", "length_m"], ascending=[False, False]).reset_index(drop=True)
    cols_csv = [
        "osm_id", "name", "highway", "nmc_zone", "length_m", "mid_lat", "mid_lon",
        "mean_ntl_4_8m", "min_ntl_4_8m", "dark_frac", "canopy_occluded_frac",
        "criticality_score", "lighting_deficit", "priority_score", "priority_tier",
        "est_solar_poles", "gmaps_url",
    ]
    cols_csv = [c for c in cols_csv if c in ranked_all.columns]
    top500_csv = rep_dir / f"{slug}_dark_streets_ranked.csv"
    ranked_all.head(500)[cols_csv].to_csv(top500_csv, index=False)

    # Aggregate named streets by (name, nmc_zone)
    named = ranked_all[ranked_all["name"].str.strip() != ""].copy()
    named_agg = (
        named.groupby(["name", "nmc_zone"], as_index=False)
        .agg(
            segments=("length_m", "count"),
            total_length_m=("length_m", "sum"),
            mean_ntl_4_8m=("mean_ntl_4_8m", "mean"),
            max_criticality=("criticality_score", "max"),
            mean_canopy_occluded=("canopy_occluded_frac", "mean"),
            priority_score=("priority_score", "mean"),
            est_solar_poles=("est_solar_poles", "sum"),
            mid_lat=("mid_lat", "first"),
            mid_lon=("mid_lon", "first"),
        )
        .sort_values(["priority_score", "est_solar_poles"], ascending=[False, False])
        .reset_index(drop=True)
    )
    named_csv = rep_dir / f"{slug}_named_streets_ranked.csv"
    named_agg.head(200).to_csv(named_csv, index=False)

    # Export QField mobile audit GeoPackage (Critical & High tiers)
    qfield = ranked_all[ranked_all["priority_tier"].isin(["Critical", "High"])].copy()
    qfield["audit_status"] = "pending"
    qfield["poles_observed"] = 0
    qfield["poles_working"] = 0
    qfield["canopy_trim_needed"] = qfield["canopy_occluded_frac"] >= 0.30
    qfield["inspector_notes"] = ""
    qfield_path = geo_dir / f"{slug}_street_audit_qfield.gpkg"
    qfield.to_file(qfield_path, driver="GPKG")

    # 2-panel Graph Criticality & Priority Dark Streets figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=180)
    ranked_all.plot(
        ax=axes[0],
        column="criticality_score",
        cmap="plasma",
        linewidth=0.75,
        legend=True,
        legend_kwds={"label": "Graph Criticality Score", "shrink": 0.72},
    )
    axes[0].set_title("Nagpur Road Graph Criticality Spine\n(Betweenness + Junctions + Blackspots)", fontweight="bold")
    axes[0].axis("off")

    ranked_all.plot(ax=axes[1], color="#d9d9d9", linewidth=0.35, alpha=0.65)
    crit_high = ranked_all[ranked_all["priority_tier"] == "Critical"].head(350)
    if not crit_high.empty:
        crit_high.plot(ax=axes[1], color="#d73027", linewidth=1.35, label="Top Critical Dark Streets")
    axes[1].scatter(
        [b["lon"] for b in NAGPUR_OFFICIAL_BLACKSPOTS],
        [b["lat"] for b in NAGPUR_OFFICIAL_BLACKSPOTS],
        s=48, c="#1a1a1a", marker="X", zorder=5, label="Official Accident Blackspots",
    )
    axes[1].set_title(
        f"Top Critical Dark Streets & QField Targets\n"
        f"Critical: {int((ranked_all['priority_tier']=='Critical').sum())} | High: {int((ranked_all['priority_tier']=='High').sum())} segments",
        fontweight="bold",
    )
    axes[1].legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    axes[1].axis("off")
    plt.tight_layout()

    existing_figs = sorted(p.name for p in fig_dir.glob("*.png"))
    fig_name = "18_nagpur_street_criticality_priority.png"
    for nm in existing_figs:
        if nm.endswith("nagpur_street_criticality_priority.png"):
            fig_name = nm
            break
    fig_path = fig_dir / fig_name
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    zone_summary = (
        ranked_all.groupby("nmc_zone", as_index=False)
        .agg(
            total_segments=("length_m", "count"),
            critical_segments=("priority_tier", lambda s: int((s == "Critical").sum())),
            high_segments=("priority_tier", lambda s: int((s == "High").sum())),
            est_solar_poles=("est_solar_poles", "sum"),
            mean_ntl_4_8m=("mean_ntl_4_8m", "mean"),
        )
        .sort_values("critical_segments", ascending=False)
        .to_dict(orient="records")
    )

    summary = {
        "total_segments_scored": int(len(ranked_all)),
        "named_corridors_scored": int(len(named_agg)),
        "tier_counts": {k: int(v) for k, v in ranked_all["priority_tier"].value_counts().to_dict().items()},
        "canopy_occluded_segments_gt30pct": int((ranked_all["canopy_occluded_frac"] >= 0.30).sum()),
        "qfield_audit_segments": int(len(qfield)),
        "total_est_solar_poles_critical_high": int(qfield["est_solar_poles"].sum()),
        "top_10_named_dark_corridors": named_agg.head(10).round(3).to_dict(orient="records"),
        "zone_breakdown": zone_summary,
        "outputs": {
            "dark_streets_csv": str(top500_csv),
            "named_streets_csv": str(named_csv),
            "qfield_gpkg": str(qfield_path),
            "figure_png": str(fig_path),
        },
    }
    rep_path = rep_dir / f"{slug}_street_priority_summary.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Street priority & QField export complete -> {rep_path}")
    return summary
