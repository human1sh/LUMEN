# LUMEN
### Physics-Guided Multi-Modal Earth Observation Fusion for Street-Level Urban Nightscapes

[![LUMEN CI](https://github.com/human1sh/LUMEN/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/human1sh/LUMEN/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/lumen/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2B%20INT8-005ced.svg)](https://onnxruntime.ai/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/pytest-30%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Lightweight Urban Nightscape Enhancement & Municipal Streetlight Audit**  
> *"In Earth Observation — as in astronomy — a super-resolution model that sharpens pixels without conserving total radiance has broken the physical measurement."*  
> Author: [@human1sh](https://github.com/human1sh) · IISER Pune BS-MS · Applied Scientist

---

## Research Summary

| | |
|---|---|
| **Question** | Can a compact physics-guided network + hierarchical cascade sharpen `~460 m` VIIRS Night-Time Lights down to `24 m` and `4.8 m` street corridors using sovereign ISRO optics while strictly conserving total radiance? |
| **Approach** | **Stage 1 (`460 m → 24 m`):** `222K`-param Dual-Branch U-Net with differentiable Gaussian PSF + `AvgPool_16` forward operator, convex SWIR `MNDWI` water & `NDVI` vegetation suppression, optical edge-aware TV, and imbalance-aware EO tail weighting (`WeightedRandomSampler` + `w_tail_imbalance`).<br>**Stage 2 (`24 m → 4.8 m`):** Exact `5 × 5` block flux-conserving disaggregation fusing ISRO LISS-4 (`5 m` NIR texture + `NDVI`), inherited LISS-3 SWIR `MNDWI`, `33,873` OSM road centerlines, and an avenue canopy-occlusion guard.<br>**Civic Operations (`NetworkX` + QField):** Graph-theoretic road criticality (betweenness + junction degree + traffic blackspot proximity) mapped onto named streets and exported as QField mobile work orders. |
| **Baselines & Validation** | Bicubic Upsampling, Optical-Index Disaggregation, `86` leak-free macro-block test tiles (`12.29 km` blocks), `28` Wald's Protocol patches (`1.536 km → 384 m`), unseen zero-shot transfer to **Pune** & **Nagpur**, and `8`-year (`2018–2025`) blackspot audit. |
| **Headline Results** | **Stage 1 (Held-Out `24 m` / Wald):** `0.34%` flux error, `92.4%` water suppression, `26.86 dB` Wald PSNR (`0.839` SSIM).<br>**Zero-Shot Nagpur (Imbalance-Aware):** **`0.151%` flux error**, **`0.899` agreement with optical built-up indices** (up from `0.719`; not independent ground-truth accuracy), `94.45%` water suppression.<br>**Stage 2 (`4.8 m` Nagpur):** **`0.000013%` block flux error**, **`39.13×` road/non-emit contrast**, `6,755` Critical/High QField segments (`42,696` est. solar poles). |
| **Limitations** | No `24 m` or `4.8 m` orbital NTL sensor exists in India to provide direct pixel-level ground truth (validated instead via Wald's Protocol, zero-shot transfer, and OSM/police blackspots). Field pole lux validation (`--poles-csv`) and sub-meter Stage 3 (`1.2 m` Cartosat-3) await municipal GIS delivery. |
| **Reproduce** | `pip install -r requirements.txt`, then run `make test` and the Quickstart stages below. |

---

## Architecture: Hierarchical 2-Stage Physics-Guided Cascade

```text
NASA VIIRS Black Marble (~460 m, VNP46A4/A3)      ISRO ResourceSat-2A LISS-3 BOA (24 m: G, R, NIR, SWIR)
                 │                                                    │
   [Area-weighted UTM 384 m]                              [NDVI + SWIR MNDWI Water Mask]
                 │                                                    │
                 └──────────────► Stage 1: DualBranchPhysicsUNet ◄────┘
                                    (222,158 params · ONNX FP32/INT8)
                                              │
                     ┌────────────────────────┴────────────────────────┐
          [PSF ⊛ + AvgPool_16]                               [24 m HD-NTL + MNDWI]
     Flux Err 0.151% · 94.5% Water↓                                    │
                                                                       ▼
ISRO LISS-4 MX (5.0 m: G, R, NIR) ──► [4.8 m Sub-Grid + 5×5 NIR Texture + Canopy Guard]
OSM Roads (33,873 segments)       ──► [Class-Aware Buffer + EDT Sidewalk Halo] ──► Stage 2: Exact 5×5 Conservation
                                                                                       │
                                                                 ┌─────────────────────┴──────────────────────┐
                                                       [4.8 m HD-NTL (0.000013% Err)]          [NetworkX Criticality + QField]
                                                        39.13× Road/Non-Emit Contrast           912 Critical · 5,843 High Streets
```

---

## 1. Quantitative Benchmarks (Stage 1: Native `24 m` & Wald's Protocol)

Evaluated on **86 held-out `24 m` ISRO test tiles** (24 spatially disjoint `12.29 km × 12.29 km` macro-blocks) and **28 held-out Wald's Protocol patches** (`1.536 km → 384 m`, 4× against true VIIRS NTL):

| Method | Block Flux Err (%) ↓ | Total Flux Bias (%) | Water Leakage ↓ (`MNDWI>0`) | Strict Veg ↓ (`NDVI>0.55`) | Urban Contrast ↑ | Built-Up AUC ↑ | Wald RMSE ↓ | Wald PSNR (dB) ↑ | Wald SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bicubic Upsampling** | 1.07% | -0.001% | 0.0% | 0.0% | 4.40× | 0.693 | 22.12 | 24.31 | 0.718 |
| **Optical-Index Disaggregation** | **0.0005%** | -0.0005% | 80.5% | 52.6% | 11.21× | **0.936** | 44.87 | 19.58 | 0.539 |
| **LUMEN Physics-Guided U-Net** | **0.34%** | **-0.286%** | **92.4%** | **53.8%** | **12.75×** | 0.829 | **17.57** | **26.86** | **0.839** |

> **Built-Up AUC Pareto tradeoff:** Because no independent ground-truth building map is used, Built-Up AUC measures **agreement with optical spectral indices, not independent accuracy**. Optical-Index Disaggregation scores higher on raw Built-Up AUC (`0.936`) because it collapses luminance directly onto land spectral indices, whereas `LUMEN` dominates **Wald PSNR (`26.86 vs 19.58 dB`), SSIM (`0.839 vs 0.539`), water suppression (`92.4% vs 80.5%`), and urban contrast (`12.75×`)**. Multi-city imbalance-aware fine-tuning lifts zero-shot Nagpur optical-index agreement from `0.719 → 0.899`.

### Zero-Shot Out-of-Distribution Transfer (Unseen Cities)

| Target City (Zero-Shot) | Model Variant | Flux Err (%) ↓ | Water Leakage ↓ (`MNDWI>0`) | Built-Up Mean NTL ↑ | Urban Contrast ↑ | Built-Up AUC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **Pune, Maharashtra** | 1-City Baseline (`24 m`) | **0.254%** | **98.0%** | — | **11.05×** | **0.820** |
| **Nagpur, Maharashtra** | 1-City Baseline (`24 m`) | 0.285% | **97.75%** | 348.72 | **9.06×** | 0.719 |
| **Nagpur, Maharashtra** | **Imbalance-Aware Multi-City** (`Pun+Blr+Hyd` fine-tuned) | **0.151%** | 94.45% | **376.68** | 8.42× | **0.899** |

---

## 2. Stage 2 (`24 m → 4.8 m` LISS-4 + OSM) & Street-Level Civic Audit (Nagpur)

- **Stage 2 Physics-Conserving Fusion (`5040 × 4880` @ `4.8 m`, `EPSG:32644`):**
  - **Block Flux Error:** **`0.000013%`** (exact `5 × 5` radiance conservation against `24 m`)
  - **Canopy-Occlusion Guard:** Protected **`134,223` canopy-covered road pixels** (`NDVI > 0.45` under avenue trees) from false suppression while keeping parks/lakes dark (`9.27` non-emitting mean vs. `362.86` road mean → **`39.13×` contrast**)
- **Graph-Theoretic Street Criticality & QField Work Orders (`33,873` segments · `218` named corridors):**
  - NetworkX shortest-path betweenness centrality + junction connectivity + road class + proximity to 10 Nagpur Traffic Police accident blackspots.
  - Flagged **`912` Critical** + **`5,843` High** segments (`6,755` exported to [nagpur_street_audit_qfield.gpkg](outputs/geotiffs/nagpur_street_audit_qfield.gpkg), `42,696` est. solar poles at `30 m` spacing) and `869` canopy-occluded corridors (`>= 30%` overhang).
- **Non-Circular Blackspot Lighting Validation (`scripts/polish_lumen_stats.py`):** Testing independent 2025 `24 m` HD-NTL radiance (`500 m` buffers, zero criticality leakage) across **10 Nagpur Traffic Police Blackspots vs 9 Well-Lit Control Junctions**:
  - Blackspots are **`31.6%` dimmer (median `661.6` vs `966.9`)** and **`42.0%` dimmer (mean `681.8` vs `1,176.0`)** — **Cliff's δ = `-0.689`** (large effect), **Mann–Whitney U = `14.0` (`p = 0.0064`)**, **20k permutation test `p = 0.0097`** (one-sided) / **`p = 0.0166`** (two-sided).
  - **2018–2025 Darkening (`Dimmed / Unremediated`):** **`4/10` blackspots vs `0/9` controls** (Fisher exact `p = 0.0542`; median change `+3.2%` vs `+15.3%`).

![Blackspot Permutation Test & CPU Economics](outputs/figures/19_lumen_blackspot_permutation_and_economics.png)

| Stage 1 (`24 m`) Comparison | Stage 2 (`4.8 m`) LISS-4 + OSM Fusion | Graph Criticality & QField Street Targets |
| :---: | :---: | :---: |
| ![Nagpur Comparison](outputs/figures/01_nagpur_comparison.png) | ![Nagpur Stage 2](outputs/figures/17_nagpur_stage2_liss4_4_8m_fusion.png) | ![Nagpur Street Priority](outputs/figures/18_nagpur_street_criticality_priority.png) |

---

## 3. ONNX CPU Inference Benchmark (`256×256 @ 24 m` tile, Intel i5-1035G1)

| Runtime | Latency (ms/tile) | Speedup vs PyTorch | Model Size (KB) | Mean Abs Diff | Rel. Flux Diff (%) |
|---|---:|---:|---:|---:|---:|
| **PyTorch CPU (FP32)** | 48.11 ms | 1.00× | 926.6 KB | — | — |
| **ONNX Runtime CPU (FP32)** | **30.38 ms** | **1.58×** | 883.7 KB | `2.5e-4` | **0.000%** |

> **Deployment guardrail:** Dynamic INT8 (`290.2 KB`, `48.98 ms`, `10.63` MAD) is excluded from production serving because dynamic quantization is slower and higher-drift than FP32 on CPU.  
> **Unit Economics (`37.75 km²/tile` @ `24 m`):** `ONNX FP32` sustains **`32.9 tiles/s` (`1,242.6 km²/s`)** — auditing all of Nagpur (`~227 km²`) in **`~0.18 s`** on a single laptop CPU.

---

## Reports, Guides & Repository Layout

- **Feynman-Style Walkthrough:** [docs/feynman_guide/LUMEN_Feynman_Guide.pdf](docs/feynman_guide/LUMEN_Feynman_Guide.pdf) (`60 pages` covering radiometry, PSF forward operators, spatial splits, civic audit, and code).
- **Municipal Briefs:** [NMC_2026_Executive_Brief.pdf](outputs/reports/NMC_2026_Executive_Brief.pdf) · [NMC_2026_Civic_Story_Report.pdf](outputs/reports/NMC_2026_Civic_Story_Report.pdf) · [NMC_Cartosat3_Data_Request_Brief.pdf](outputs/reports/NMC_Cartosat3_Data_Request_Brief.pdf).
- **Ranked Street Tables:** [nagpur_dark_streets_ranked.csv](outputs/reports/nagpur_dark_streets_ranked.csv) · [nagpur_named_streets_ranked.csv](outputs/reports/nagpur_named_streets_ranked.csv).

```text
10_NMC_LUMEN/
├── .github/workflows/ci.yml      # Ruff lint + pytest CI on push/PR
├── main.py                       # Unified CLI entrypoint (`all`, `city`, `liss4_fusion`, `street_priority`, etc.)
├── Makefile                      # Convenience targets (`make lint`, `make test`, `make liss4-fusion`, etc.)
├── CITATION.cff                  # Software citation metadata
├── pyproject.toml                # PEP 621 metadata, pytest & ruff config
├── requirements.txt              # Python dependencies
├── configs/                      # Grid (16x = 384m), physics loss weights, Bhoonidhi & ONNX configs
├── checkpoints/                  # Pretrained Stage 1, Wald, Imbalance-Aware & ONNX FP32/INT8 checkpoints
├── data/
│   ├── ntl/                      # All-India VIIRS Black Marble mosaic + Nagpur multi-year stack
│   ├── train/                    # Multi-city ISRO ResourceSat-2A LISS-3 BOA scenes (pune, bengaluru, hyderabad)
│   └── test/nagpur/              # Nagpur test AOI: LISS-3 (24 m), LISS-4 (5 m), Black Marble & OSM roads (.gpkg)
├── src/
│   ├── config.py, bhoonidhi.py, blackmarble.py, preprocessing.py, dataset.py
│   ├── baselines.py, physics.py, model.py, train.py, train_multicity.py
│   ├── evaluate.py, infer.py, export_onnx.py, city_pipeline.py, viz.py
│   ├── road_isolation.py         # 24 m roadway isolation (OSM/vector + optional SAR) & GT verification
│   ├── stage2_liss4_fusion.py    # Stage 2 (24 m -> 4.8 m) LISS-4 + OSM + canopy-guarded conservation
│   ├── street_priority.py        # NetworkX graph criticality, named-street ranking & QField .gpkg export
│   └── nmc_audit.py, nmc_liss4.py, nmc_safety_trends.py, nmc_extra_viz.py, nmc_simple_viz.py
├── tests/                        # 30 pytest unit & artifact verification tests
└── outputs/
    ├── figures/                  # Chronologically numbered (01–18) comparison, audit & fusion PNGs
    ├── geotiffs/                 # 24 m / 4.8 m HD-NTL GeoTIFFs + QField mobile audit GeoPackage
    └── reports/                  # Executive PDFs, ranked street CSVs & JSON evaluation summaries
```

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run static lint & unit/artifact verification tests (30 tests)
make lint && make test

# Run full Stage 1 ISRO LISS-3 BOA training & evaluation pipeline
python main.py all

# Run any Indian city or district zero-shot via ISRO Bhoonidhi (uses .env or --bhoonidhi-prompt)
python main.py city --place "Pune, India" --sensor liss3

# Run Nagpur roadway isolation, Stage 2 (24 m -> 4.8 m) fusion & graph-criticality QField export
python main.py road_isolation liss4_fusion street_priority
```

---

## What a Hiring Team Can Reuse Tomorrow
- **Compact Model & Civic Export:** `222K`-param `DualBranchPhysicsUNet` (ONNX FP32/INT8), exact `5×5` block flux-conserving Stage 2 (`0.000013%` err), and `NetworkX` criticality → QField work-order export.
- **Plug-and-Play Field Validation:** `scripts/validate_field_lux.py` (pre-registered Spearman rank-correlation + 1000× bootstrap CI; supports `--synthetic-demo --seed 7`). *Note: `0.899` Nagpur score measures agreement with optical built-up indices, not independent radiometric accuracy.*
- **Uncertainty & Stability Audit (`scripts/audit_extrapolation_uncertainty.py` → `outputs/reports/extrapolation_uncertainty_audit.json`):** `384 m` flux residual (`n=3,797` valid cells): `p50=0.181`, `p90=0.876`, `p99=2.371`; 8-year (`2018–2025`) `24 m` temporal variability (`909,526` lit px): `CV p50=0.172`, `p90=0.377`, only **`3.24%`** high-volatility (`CV > 0.5`).
