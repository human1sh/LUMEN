from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config


def test_configs_load_cleanly() -> None:
    for cfg_name in ("configs/default.yaml", "configs/fast_dev.yaml"):
        cfg = load_config(cfg_name)
        assert cfg["grid"]["scale_factor"] == 16
        assert cfg["grid"]["tile_size_hr"] == cfg["grid"]["tile_size_lr"] * cfg["grid"]["scale_factor"]
        assert "paths" in cfg and "training" in cfg


def test_trained_reports_meet_physics_targets() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["paths"]["reports_dir"])
    metrics_path = reports_dir / "metrics_full.csv"
    nagpur_metrics_path = reports_dir / "nagpur_metrics.csv"
    onnx_path = reports_dir / "onnx_benchmark.json"

    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        unet = df[df["method"] == "Physics-Guided Dual-Branch U-Net"].iloc[0]
        bic = df[df["method"] == "Bicubic Upsampling"].iloc[0]
        assert unet["flux_rel_l1_blk_pct"] < 1.0
        assert unet["water_leakage_reduction_pct"] > 90.0
        assert unet["wald_psnr_db"] > bic["wald_psnr_db"]
        assert unet["wald_ssim"] > bic["wald_ssim"]
    elif nagpur_metrics_path.exists():
        df = pd.read_csv(nagpur_metrics_path)
        unet = df[df["method"] == "LUMEN Physics-Guided U-Net"].iloc[0]
        assert unet["flux_rel_l1_blk_pct"] < 1.0
        assert unet["water_leakage_reduction_pct"] > 90.0
    else:
        pytest.skip("Neither metrics_full.csv nor nagpur_metrics.csv generated yet")

    if onnx_path.exists():
        with open(onnx_path, "r", encoding="utf-8") as f:
            bench = json.load(f)
        assert bench["onnx_fp32_cpu"]["rel_flux_diff_pct"] < 0.01
        assert bench["speedup_fp32_vs_pt"] > 1.0
