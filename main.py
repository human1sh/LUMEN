#!/usr/bin/env python3
"""
LUMEN — Unified CLI Entrypoint
Physics-Guided Multi-Modal Fusion for High-Definition Nightscapes.

Examples:
    # Full Delhi NCR training & evaluation pipeline
    python main.py all

    # Individual or chained stages
    python main.py eda
    python main.py preprocess baselines
    python main.py train train_wald eval
    python main.py onnx infer viz

    # Any city / district in India using ISRO Bhoonidhi (LISS-3 / LISS-4) + local VIIRS NTL
    python main.py city --place "Jaipur, India" --bhoonidhi-prompt
    python main.py city --place "Bengaluru, India" --bhoonidhi-user USER --bhoonidhi-password PASS
    python main.py city --place "Delhi, India" --liss3-zip data/raw/LISS3_Delhi.zip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.blackmarble import fetch_city_blackmarble_stack
from src.city_pipeline import resolve_aoi_bbox, run_city_pipeline, slugify_name
from src.config import load_config
from src.evaluate import evaluate_all_methods
from src.export_onnx import export_and_benchmark_onnx
from src.infer import run_full_scene_inference
from src.nmc_audit import run_nmc_audit
from src.nmc_extra_viz import run_nmc_extra_viz
from src.nmc_liss4 import run_nagpur_liss4_repurpose
from src.nmc_safety_trends import run_nmc_safety_trends
from src.nmc_simple_viz import run_nmc_simple_viz
from src.road_isolation import run_road_isolation
from src.stage2_liss4_fusion import run_stage2_liss4_fusion
from src.street_priority import run_street_priority
from src.preprocessing import run_preprocessing
from src.train import train_main_30m_model, train_wald_480m_model
from src.train_multicity import train_multicity_model
from src.viz import generate_comparison_figures

ALL_STAGES = ["preprocess", "baselines", "train", "train_wald", "eval", "onnx", "infer", "viz"]
CHOICES = ["all", "eda", "city", "blackmarble", "nmc_audit", "nmc_trends", "nmc_viz", "nmc_simple_viz", "nagpur_liss4", "road_isolation", "liss4_fusion", "street_priority", "train_multicity", *ALL_STAGES]


def run_stage(stage: str, cfg: dict, args: argparse.Namespace) -> None:
    if stage == "eda":
        from scripts.eda import run_eda
        run_eda(cfg)
    elif stage == "city":
        run_city_pipeline(
            cfg,
            place=args.place,
            bbox_str=args.bbox,
            aoi_vector=args.aoi,
            city_name=args.name,
            source=args.source,
            sensor=args.sensor,
            bhoonidhi_user=args.bhoonidhi_user,
            bhoonidhi_password=args.bhoonidhi_password,
            bhoonidhi_prompt=args.bhoonidhi_prompt,
            liss3_zip=args.liss3_zip,
            b3_local=args.b3,
            b4_local=args.b4,
            b5_local=args.b5,
            swir_local=args.swir,
            max_cloud=args.max_cloud,
        )
    elif stage == "blackmarble":
        if args.place or args.bbox or args.aoi:
            bbox, label = resolve_aoi_bbox(place=args.place, bbox_str=args.bbox, aoi_vector=args.aoi)
            slug = slugify_name(args.name or label)
        else:
            bbox = (78.9752182, 21.0329736, 79.1988461, 21.2510022)
            slug = args.name or "nagpur"
        fetch_city_blackmarble_stack(bbox, Path(cfg["project_root"]) / "data" / "test" / slug / "blackmarble", project_root=Path(cfg["project_root"]))
    elif stage == "nmc_audit":
        run_nmc_audit(cfg, slug=args.name or "nagpur")
    elif stage == "nmc_trends":
        run_nmc_safety_trends(cfg, slug=args.name or "nagpur")
    elif stage == "nmc_viz":
        run_nmc_extra_viz(cfg, slug=args.name or "nagpur")
    elif stage == "nmc_simple_viz":
        run_nmc_simple_viz(cfg, slug=args.name or "nagpur")
    elif stage == "nagpur_liss4":
        run_nagpur_liss4_repurpose(cfg, slug=args.name or "nagpur")
    elif stage == "road_isolation":
        run_road_isolation(
            cfg,
            slug=args.name or "nagpur",
            sar_tif=args.sar_tif,
            roads_vector=args.roads_vector,
            poles_csv=args.poles_csv,
        )
    elif stage == "liss4_fusion":
        run_stage2_liss4_fusion(
            cfg,
            slug=args.name or "nagpur",
            roads_vector=args.roads_vector,
        )
    elif stage == "street_priority":
        run_street_priority(
            cfg,
            slug=args.name or "nagpur",
            roads_vector=args.roads_vector,
        )
    elif stage == "train_multicity":
        train_multicity_model(cfg)
    elif stage == "preprocess":
        run_preprocessing(cfg)
    elif stage == "baselines":
        df = evaluate_all_methods(cfg, include_model=False)
        print("\n=== CLASSICAL BASELINES BENCHMARK ===")
        print(df.to_string(index=False))
    elif stage == "train":
        train_main_30m_model(cfg)
    elif stage == "train_wald":
        train_wald_480m_model(cfg)
    elif stage == "eval":
        df = evaluate_all_methods(cfg, include_model=True)
        print("\n=== FULL 4-PILLAR QUANTITATIVE EVALUATION ===")
        print(df.to_string(index=False))
    elif stage == "onnx":
        export_and_benchmark_onnx(cfg)
    elif stage == "infer":
        run_full_scene_inference(cfg)
    elif stage == "viz":
        generate_comparison_figures(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LUMEN: Run the full pipeline (`all`), individual stages, or `city` for any Indian city/district."
    )
    parser.add_argument(
        "stages",
        nargs="+",
        choices=CHOICES,
        help="Stage(s) to execute in order, 'all' for full pipeline, or 'city' for any Indian city/district.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")

    # Any-city / district AOI arguments
    aoi_grp = parser.add_argument_group("City / District AOI Options (stage='city')")
    aoi_grp.add_argument("--place", type=str, default=None, help="City or district name in India (e.g. 'Bengaluru, India').")
    aoi_grp.add_argument("--bbox", type=str, default=None, help="Custom WGS84 bbox: 'min_lon,min_lat,max_lon,max_lat'.")
    aoi_grp.add_argument("--aoi", type=str, default=None, help="Path to GeoJSON/Shapefile boundary polygon.")
    aoi_grp.add_argument("--name", type=str, default=None, help="Optional output folder name for the city/district.")

    # ISRO Bhoonidhi credentials & sensor selection
    isro_grp = parser.add_argument_group("ISRO Bhoonidhi Data & Credentials")
    isro_grp.add_argument(
        "--source",
        choices=["bhoonidhi", "planetary-computer"],
        default="bhoonidhi",
        help="Optical data source for `city` stage (default: 'bhoonidhi' ISRO LISS-3/4; fallback: 'planetary-computer').",
    )
    isro_grp.add_argument(
        "--sensor",
        choices=["liss3", "liss4", "landsat9"],
        default="liss3",
        help="Optical sensor type & radiometric scaling (default: 'liss3' ISRO Resourcesat-2/2A).",
    )
    isro_grp.add_argument("--bhoonidhi-user", type=str, default=None, help="ISRO Bhoonidhi User ID (or set BHOONIDHI_USER_ID).")
    isro_grp.add_argument("--bhoonidhi-password", type=str, default=None, help="ISRO Bhoonidhi Password (or set BHOONIDHI_PASSWORD).")
    isro_grp.add_argument(
        "--bhoonidhi-prompt",
        action="store_true",
        help="Prompt interactively for ISRO Bhoonidhi credentials (password hidden).",
    )
    isro_grp.add_argument("--liss3-zip", type=str, default=None, help="Offline Bhoonidhi LISS-3/LISS-4 product ZIP or extracted folder.")

    # Direct local band overrides
    local_grp = parser.add_argument_group("Offline Local Band Overrides")
    local_grp.add_argument("--b3", type=str, default=None, help="Local Green band GeoTIFF (LISS-3 Band2 / Landsat B3).")
    local_grp.add_argument("--b4", type=str, default=None, help="Local Red band GeoTIFF (LISS-3 Band3 / Landsat B4).")
    local_grp.add_argument("--b5", type=str, default=None, help="Local NIR band GeoTIFF (LISS-3 Band4 / Landsat B5).")
    local_grp.add_argument("--swir", type=str, default=None, help="Optional local SWIR band GeoTIFF (LISS-3 Band5) for MNDWI.")
    local_grp.add_argument("--max-cloud", type=float, default=15.0, help="Max cloud cover %% for remote search (default: 15).")
    local_grp.add_argument("--sar-tif", type=str, default=None, help="Optional SAR GeoTIFF for roadway fusion.")
    local_grp.add_argument("--roads-vector", type=str, default=None, help="Optional local road centerline vector (.gpkg/.geojson).")
    local_grp.add_argument("--poles-csv", type=str, default=None, help="Optional NMC streetlight pole GIS/lux CSV for ground-truth verification.")

    args = parser.parse_args()
    cfg = load_config(args.config)

    stages_to_run = ALL_STAGES if "all" in args.stages else args.stages
    for stage in stages_to_run:
        print(f"\n==================== STAGE: {stage.upper()} ====================")
        run_stage(stage, cfg, args)


if __name__ == "__main__":
    main()
