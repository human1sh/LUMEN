# LUMEN Technical Summary: Nagpur Solar Streetlight & Nightscape Audit (SNO. 53)

**Indigenous Optical Backbone:** ISRO ResourceSat-2A **LISS-3 BOA (24 m, 4 bands incl. SWIR, `2026-11-19`)** + **LISS-4 MX70 (5.0 m, G/R/NIR, `2026-11-14`)**  
**Single-Source Radiance Archive:** NASA Black Marble Collection 002 **`VNP46A4.002` (Annual, 2018–2025)** + **`VNP46A3.002` (Nov 2026 Monthly Anchor)**  
**Spatial Footprint:** `EPSG:32644` | WGS84 `[78.9752°E–79.1988°E, 21.0330°N–21.2510°N]`

---

## 1. Zero-Shot Model Benchmark (1-City vs. 4-City Pan-Indian Training)

Nagpur was **100% held out** during all training. Expanding training from 1 city (Delhi NCR) to 4 ecologically diverse Indian cities (**Delhi NCR + Pune + Bengaluru + Hyderabad**, 418 train / 62 val tiles) lifted Nagpur's Built-Up AUC by **+12.7 points** and tightened radiance conservation error by **22%**:

| Method (Zero-Shot on Nagpur) | Block Flux Err (%) ↓ | Water Leakage ↓ vs Bicubic | Dense Veg (`NDVI>0.55`) ↓ | Urban Contrast ↑ | Built-Up AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Bicubic Upsampling | 0.823% | 0.0% | 90.21 | 2.08× | 0.799 |
| Optical-Index Baseline | **0.001%** | 73.74% | 31.26 | 7.90× | **0.969** |
| LUMEN 1-City (Delhi → Nagpur) | 0.285% | **97.75%** | **25.83** | **9.06×** | 0.719 |
| **LUMEN 4-City (Del+Pun+Blr+Hyd → Nagpur)** | **0.223%** | 95.95% | 32.69 | 8.01× | **0.846** |

![1-City vs 4-City Zero-Shot Ablation](../figures/nagpur_1city_vs_4city_ablation.png)

---

## 2. Urban Core & Citywide Diagnostics (24 m LISS-3)

![Nagpur 5-Panel Comparison](../figures/nagpur_comparison.png)

![Nagpur Citywide Diagnostics](../figures/nagpur_diagnostics.png)

---

## 3. Multi-Scale Strategy: 24 m Science + 5.0 m Street Navigation

- **24 m LISS-3 + VIIRS (`16×`):** Physically honest flux conservation (`0.22%–0.31%` across all 8 years `2018–2025`) and SWIR `MNDWI` non-built masking (`96%–97.8%` false water-skyglow suppression).
- **5.0 m LISS-4 (`4884 × 4704` px, `100%` valid):** Resolves `135.79 km²` of unmixed roads and residential blocks for street-level pole placement, including a **100% Pure-ISRO 5.0 m True-Color RGB** (`nagpur_isro_only_truecolor_5m.png`, `R² = 0.813` R / `0.781` G / `0.749` B).

![5.0 m ISRO LISS-4 Priority Street Zooms](../figures/nagpur_liss4_5_8m_priority_zooms.png)

---

## 4. Full Stakeholder Package (SNO. 53 Solar Streetlights)

- **Plain-Language Civic Report:** `NMC_2026_Civic_Story_Report.md` / `NMC_2026_Civic_Story_Report.pdf`
- **Technical Executive Brief:** `NMC_2026_Executive_Brief.md` / `NMC_2026_Executive_Brief.pdf`
- **20-Slide Presentation Deck:** `NMC_2026_Solar_Streetlight_Presentation.tex` / `NMC_2026_Solar_Streetlight_Presentation.pdf`
