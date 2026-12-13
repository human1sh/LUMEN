from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from src.model import DualBranchPhysicsUNet


def export_and_benchmark_onnx(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Export trained DualBranchPhysicsUNet to FP32 ONNX and dynamic INT8 ONNX,
    then benchmark CPU latency and numerical fidelity vs. PyTorch.
    """
    paths = cfg["paths"]
    scale = int(cfg["grid"]["scale_factor"])
    tile_hr = int(cfg["grid"]["tile_size_hr"])
    tile_lr = int(cfg["grid"]["tile_size_lr"])
    opset = int(cfg["onnx"]["opset"])
    n_runs = int(cfg["onnx"]["benchmark_runs"])
    n_warmup = int(cfg["onnx"]["warmup_runs"])

    ckpt_path = Path(paths["checkpoints_dir"]) / "lumen_unet_isro_24m_best.pt"
    model = DualBranchPhysicsUNet(
        in_optical_ch=int(cfg["model"]["in_optical_ch"]),
        in_ntl_ch=int(cfg["model"]["in_ntl_ch"]),
        base_ch=int(cfg["model"]["base_channels"]),
        scale=scale,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    model.eval()

    out_dir = Path(paths["checkpoints_dir"])
    fp32_path = out_dir / "lumen_unet_isro_24m_fp32.onnx"
    int8_path = out_dir / "lumen_unet_isro_24m_int8.onnx"

    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    dummy_opt_np = rng.uniform(0.0, 0.5, size=(1, 5, tile_hr, tile_hr)).astype(np.float32)
    dummy_ntl_np = rng.uniform(0.0, 200.0, size=(1, 1, tile_lr, tile_lr)).astype(np.float32)
    dummy_opt = torch.from_numpy(dummy_opt_np)
    dummy_ntl = torch.from_numpy(dummy_ntl_np)

    # Export FP32 ONNX (use legacy TorchScript exporter for broad opset compatibility)
    torch.onnx.export(
        model,
        (dummy_opt, dummy_ntl),
        str(fp32_path),
        input_names=["optical_hr", "ntl_lr"],
        output_names=["hd_ntl_hr"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    # Dynamic INT8 quantization (weights quantized to QInt8 for CPU speedup)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # PyTorch reference output & latency
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy_opt, dummy_ntl)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            pt_out = model(dummy_opt, dummy_ntl)
        pt_ms = 1000.0 * (time.perf_counter() - t0) / n_runs
    pt_np = pt_out.numpy()

    def _bench_ort(onnx_file: Path) -> Dict[str, float]:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_file), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        feeds = {"optical_hr": dummy_opt_np, "ntl_lr": dummy_ntl_np}
        for _ in range(n_warmup):
            _ = sess.run(None, feeds)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            out = sess.run(None, feeds)[0]
        ms = 1000.0 * (time.perf_counter() - t0) / n_runs
        abs_diff = np.abs(out - pt_np)
        return {
            "latency_ms": round(ms, 2),
            "max_abs_diff": float(abs_diff.max()),
            "mean_abs_diff": float(abs_diff.mean()),
            "rel_flux_diff_pct": float(100.0 * np.abs(out.sum() - pt_np.sum()) / max(pt_np.sum(), 1e-6)),
            "size_kb": round(onnx_file.stat().st_size / 1024.0, 1),
        }

    fp32_stats = _bench_ort(fp32_path)
    int8_stats = _bench_ort(int8_path)

    results = {
        "input_shape_hr": [1, 5, tile_hr, tile_hr],
        "input_shape_lr": [1, 1, tile_lr, tile_lr],
        "pytorch_cpu": {
            "latency_ms": round(pt_ms, 2),
            "size_kb": round(ckpt_path.stat().st_size / 1024.0, 1),
        },
        "onnx_fp32_cpu": fp32_stats,
        "onnx_int8_cpu": int8_stats,
        "speedup_fp32_vs_pt": round(pt_ms / max(fp32_stats["latency_ms"], 1e-6), 2),
        "speedup_int8_vs_pt": round(pt_ms / max(int8_stats["latency_ms"], 1e-6), 2),
    }

    rep_path = Path(paths["reports_dir"]) / "onnx_benchmark.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== ONNX CPU BENCHMARK (256x256 @ 30m tile) ===")
    print(json.dumps(results, indent=2))
    return results
