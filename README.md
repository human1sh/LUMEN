# LUMEN — Physics-Guided Multi-Modal Fusion for High-Definition Nightscapes

**LUMEN** is a compact, physics-faithful Earth Observation super-resolution pipeline that fuses coarse **VIIRS Black Marble Night-Time Lights** (`VNP46A4`, ~460 m) with **ISRO Bhoonidhi optical imagery** (**Resourcesat-2A LISS-3 BOA**, **24 m**, Green/Red/NIR + SWIR `BAND5`, deriving `NDVI` and SWIR `MNDWI`) across **Delhi NCR and any city or district in India** (`16×` spatial downscaling).

Positioned as a lightweight EO transfer of physics-guided multi-modal restoration (`KINETIC`), LUMEN pairs a **Dual-Branch U-Net** (`222,158` parameters) with a **differentiable PSF + block-aggregation forward operator**, explicit **radiance-conservation** and **convex water/vegetation suppression** constraints, **leak-free macro-block spatial splits**, **Wald's Protocol cross-scale validation**, and **ONNX FP32/INT8 CPU benchmarking**.

---

## Repository Layout

```text
10_NMC_LUMEN/
├── main.py                       # Unified CLI entrypoint (`all`, individual stages, or `city`)
├── Makefile                      # Convenience targets (`make test`, `make city`, `make all`, etc.)
├── pyproject.toml                # PEP 621 package metadata, pytest & ruff config
├── requirements.txt              # Minimum dependency versions
├── LICENSE                       # MIT License
├── .env.example                  # Template for ISRO Bhoonidhi credentials (copy to .env)
├── .gitignore                    # Ignores .env, large rasters/zips/tiles, checkpoints & GeoTIFFs
├── configs/
│   ├── default.yaml              # Grid (16x = 384m), split seeds, physics loss weights, Bhoonidhi & ONNX
│   └── fast_dev.yaml             # Lightweight 2-epoch CPU smoke-test config
├── checkpoints/                  # Absolute reusable model weights & ONNX exports (not under any city)
│   ├── lumen_unet_isro_24m_best.pt
│   ├── lumen_unet_wald_384m_best.pt
│   ├── lumen_unet_isro_24m_fp32.onnx
│   └── lumen_unet_isro_24m_int8.onnx
├── data/
│   ├── ntl/                      # Shared all-India VIIRS Black Marble NTL mosaic + per-city Black Marble stacks
│   ├── train/                    # Multi-city ISRO ResourceSat-2A LISS-3 BOA training scenes (pune, bengaluru, hyderabad)
│   └── test/nagpur/              # Nagpur test AOI: LISS-3 (24 m), LISS-4 (5 m), Black Marble, & OSM roads GeoPackage
├── src/
│   ├── __init__.py
│   ├── config.py                 # YAML config loader
│   ├── bhoonidhi.py              # ISRO Bhoonidhi STAC API auth, quicklook cloud screening, LISS-3/4 & MNDWI
│   ├── blackmarble.py            # NASA Black Marble (VNP46A4/VNP46A3) CMR search & HDF5 ingestion
│   ├── city_pipeline.py          # Any-city/district India inference + GeoTIFFs, figures & reports
│   ├── preprocessing.py          # ISRO BOA scaling, NDVI/MNDWI, UTM alignment, leak-free macro-block splits
│   ├── baselines.py              # Bicubic upsampling + Optical-Index weighted disaggregation
│   ├── physics.py                # Differentiable PSF+block forward operator & convex leakage physics loss
│   ├── model.py                  # Compact Dual-Branch Physics-Guided U-Net (222,158 params)
│   ├── dataset.py                # Leak-free 24m tile dataset & Wald's Protocol (1.536km -> 384m) dataset
│   ├── train.py                  # Native 24m ISRO LISS-3 BOA training + Wald's Protocol training
│   ├── train_multicity.py        # Multi-city (Pune/Bengaluru/Hyderabad) training pipeline
│   ├── evaluate.py               # 4-pillar quantitative benchmark
│   ├── infer.py                  # Low-RAM tiled full-scene 24m GeoTIFF + residual/leakage export
│   ├── export_onnx.py            # FP32 & INT8 ONNX export + CPU latency/fidelity benchmark
│   ├── road_isolation.py         # Roadway corridor isolation (OSM/vector + optional SAR) & GT verification
│   ├── stage2_liss4_fusion.py    # Stage 2 (24 m -> 4.8 m) LISS-4 + OSM road + canopy-guarded fusion
│   ├── street_priority.py        # Graph-theoretic road criticality, named-street ranking & QField .gpkg export
│   ├── nmc_audit.py              # Nagpur Municipal Corporation ward/zone streetlight & darkspot audit
│   ├── nmc_liss4.py              # Nagpur 5 m LISS-4 feature & corridor analysis
│   ├── nmc_safety_trends.py      # Multi-year NTL safety & trend analytics
│   ├── nmc_extra_viz.py          # Diagnostic & ward-level visualizations
│   ├── nmc_simple_viz.py         # Executive/civic presentation figures
│   └── viz.py                    # Multi-site comparison & diagnostic plots
├── docs/
│   ├── feynman_guide/            # 60-page technical walkthrough (LUMEN_Feynman_Guide.pdf)
│   └── references/               # Problem statement reference PDFs
├── scripts/
│   ├── eda.py                    # Standalone raw raster EDA script
│   └── run_pipeline.py           # Compatibility CLI wrapper delegating to main.py
├── tests/                        # 30 pytest unit & artifact verification tests
└── outputs/
    ├── figures/                  # Comparison, audit, & roadway isolation PNGs
    ├── geotiffs/                 # QGIS-ready 24m HD-NTL, road-only HD-NTL, NDVI/MNDWI & residuals
    └── reports/                  # PDF-ready briefs, findings, metrics.{csv,json}, & summaries
```

---

## Quantitative Benchmark (4-Pillar Evaluation on Native 24 m ISRO LISS-3 BOA)

Evaluated on **86 held-out 24 m ISRO test tiles** (24 spatially disjoint `12.29 km × 12.29 km` macro-blocks) and **28 held-out Wald's Protocol patches** (`1.536 km → 384 m`, 4× against true VIIRS NTL):

| Method | Block Flux Err (%) ↓ | Total Flux Bias (%) | Water Leakage ↓ (`MNDWI>0`) | Strict Veg ↓ (`NDVI>0.55`) | Urban Contrast Ratio ↑ | Built-Up AUC ↑ | Wald RMSE ↓ | Wald PSNR (dB) ↑ | Wald SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bicubic Upsampling** | 1.07% | -0.001% | 0.0% | 0.0% | 4.40× | 0.693 | 22.12 | 24.31 | 0.718 |
| **Optical-Index Disaggregation** | **0.0005%** | -0.0005% | 80.5% | 52.6% | 11.21× | **0.936** | 44.87 | 19.58 | 0.539 |
| **LUMEN Physics-Guided U-Net (Ours)** | **0.34%** | **-0.286%** | **92.4%** | **53.8%** | **12.75×** | 0.829 | **17.57** | **26.86** | **0.839** |

---

## Zero-Shot Any-City Verification (Live ISRO Bhoonidhi `ResourceSat-2A_LISS3_BOA`, 24 m)

Using the single ISRO-trained checkpoint (`checkpoints/lumen_unet_isro_24m_best.pt`) with **zero retraining**, `python main.py city --place "Pune, India"` achieved:

| City (Unseen Zero-Shot) | ISRO Scene (`ResourceSat-2A_LISS3_BOA`) | Resolution | Flux Err (%) ↓ | Water Leakage ↓ (`MNDWI>0`) | Strict Veg ↓ (`NDVI>0.55`) | Urban Contrast ↑ | Built-Up AUC ↑ |
|---|---|---|---:|---:|---:|---:|---:|
| **Pune, Maharashtra** | `RA325OCT2026051279009500059PSANSTUCSRHTDF` | `24 m` (`1664×1584`, `100%` valid) | **0.254%** | **98.0%** | **69.1%** | **11.05×** | **0.820** |

Outputs are automatically written to `outputs/pune/{figures,geotiffs,reports}` (including PDF-ready `outputs/pune/reports/Summary.md`).

---

## ONNX CPU Inference Benchmark (`256×256 @ 24 m` tile, Intel i5-1035G1)

| Runtime | Latency (ms/tile) | Speedup vs PyTorch | Model Size (KB) | Mean Abs Diff | Rel. Flux Diff (%) |
|---|---:|---:|---:|---:|---:|
| **PyTorch CPU (FP32)** | 48.11 ms | 1.00× | 926.6 KB | — | — |
| **ONNX Runtime CPU (FP32)** | **30.38 ms** | **1.58×** | 883.7 KB | `2.5e-4` | **0.000%** |
| **ONNX Runtime CPU (Dynamic INT8)** | 48.98 ms | 0.98× | **290.2 KB (3.2× smaller)** | `10.63` | 0.028% |

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full ISRO LISS-3 BOA training & evaluation pipeline
python main.py all

# Run any Indian city or district zero-shot via ISRO Bhoonidhi (uses .env or --bhoonidhi-prompt)
# Outputs written to outputs/<city>/{figures,geotiffs,reports} including PDF-ready reports/Summary.md
python main.py city --place "Pune, India" --sensor liss3
python main.py city --place "Bengaluru, India" --bhoonidhi-prompt
python main.py city --place "Hyderabad, India" --liss3-zip data/hyderabad/raw/LISS3.zip

# Compile any city's Summary.md to PDF (or use VS Code Markdown Preview -> Export PDF)
cd outputs/pune/reports && pandoc Summary.md -o pune_Summary.pdf --pdf-engine=xelatex

# Run Nagpur roadway illumination isolation (uses cached OSM roads or --roads-vector)
python main.py road_isolation

# Run Stage 2 (24 m -> 4.8 m) LISS-4 + OSM Road + Canopy-Guarded fusion
python main.py liss4_fusion

# Rank named dark streets by graph criticality & export QField mobile audit GeoPackage
python main.py street_priority

# Run unit & artifact verification tests (30 tests)
make test
```
