---
title: "LUMEN × NMC 2026: Zero-Shot 24 m Night-Lights & Solar Streetlight Priority Audit for Nagpur"
subtitle: "Indigenous ISRO ResourceSat-2A (LISS-3 + LISS-4) & NASA Black Marble VNP46A4.002 (2018–2025) Technical Brief"
author: "LUMEN Earth Observation Analytics (ISRO Topic 16 · Zero-Shot Transfer)"
date: "November 2026"
geometry: "margin=0.72in"
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
---

# Executive Summary

This technical brief presents an autonomous, zero-shot **24 m High-Definition Nighttime Lights (HD-NTL)** audit for **Nagpur, Maharashtra**, focused strictly on **NMC 2026 Budget SNO. 53 — Citywide Solar Streetlight Transition (Electrical Dept, Shri. Rajendra Rathod)** and road-safety dark-spot prioritization.

By fusing indigenous **ISRO ResourceSat-2A LISS-3 BOA (24 m, 4 bands incl. SWIR, `2026-11-19`)** and **ISRO LISS-4 (5.0 m, `2026-11-14`)** with **8 homogeneous years of NASA Black Marble Collection 002 (`VNP46A4.002`, 2018–2025)** plus **Nov 2026 (`VNP46A3.002`)** as a Phase-2 monthly verification anchor, LUMEN delivers:

1. **SNO. 53 Top-20 Solar Streetlight Dark-Spot Register:** Isolates contiguous under-lit built-up pockets (`NDVI < 0.20`, `MNDWI < 0.0`, bottom 25% radiance) and exports GPS centroids + polygons to QGIS-ready GeoPackage and CSV (`10.30 ha` in 2025, heavily concentrated in **Zone 6: Gandhibagh** and **Zone 10: Mangalwari**).
2. **8-Year Streetlight Trend & Zone Deficit Index (SPMDI, 0–100):** Pixel-wise OLS regression across `2018–2025` reveals citywide growth (`+24.9%`) alongside persistent 8-year declines in **Mangalwari (`71.8`)**, **Gandhibagh (`65.6`)**, and **Hanuman Nagar (`58.2`)**.
3. **Road-Safety Blackspot Audit:** Evaluates 500 m buffers around 10 official Nagpur Traffic Police blackspots—confirming high-mast brightening at 5 sites and flagging **4 darkening blackspots** (**Mankapur Square, Hingna T-Point, Indora Chowk, Dighori Naka**) for urgent Phase-1 solar high-mast upgrades.

---

# 1. Scientific Validation & 4-City Pan-Indian Generalization

On Nagpur (`1008 x 976` px @ 24 m, `EPSG:32644`, `99.1%` valid), LUMEN achieves `< 0.31%` coarse-pixel flux conservation error across all eight years (`2018–2025`). Training a **4-City Pan-Indian model** (`checkpoints/lumen_unet_isro_4city_24m_best.pt`) on **418 balanced tiles across Delhi NCR, Pune, Bengaluru, and Hyderabad**—keeping **Nagpur 100% held out**—boosted Built-Up AUC by **+12.7 points** and tightened flux error by **22%**:

| Method (Strictly Zero-Shot on Held-Out Nagpur) | Block Flux Err (%) ↓ | Total Flux Bias (%) | Water Mean NTL (`MNDWI>0`) ↓ | Water Leakage ↓ vs Bicubic | Dense Veg (`NDVI>0.55`) ↓ | Urban Contrast ↑ | Built-Up AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bicubic Upsampling** | 0.823% | +0.004% | 198.69 | 0.0% | 90.21 | 2.08× | 0.799 |
| **Optical-Index Baseline** | **0.001%** | **-0.001%** | 52.18 | 73.7% | 31.26 | 7.90× | **0.969** |
| **LUMEN 1-City (Delhi → Nagpur)** | 0.285% | +0.023% | **4.48** | **97.8%** | **25.83** | **9.06×** | 0.719 |
| **LUMEN 4-City (Del+Pun+Blr+Hyd → Nagpur)** | **0.223%** | -0.144% | 8.06 | 96.0% | 32.69 | 8.01× | **0.846** |

*Honest Scientific Note:* The Optical-Index baseline mechanically multiplies VIIRS by `(1 - NDVI)`, yielding `0.969` pixel AUC by construction while still leaking `52.18 NTL` onto non-emitting water surfaces. LUMEN suppresses water skyglow **6.5×–11.7× further** while preserving internal urban radiance gradients required to detect dark built-up pockets.

![1-City vs. 4-City Pan-Indian Zero-Shot Ablation on Nagpur](../figures/nagpur_1city_vs_4city_ablation.png)

---

# 2. Historical NMC Streetlighting Context & 8-Year Trajectory (2018–2025)

Public records of NMC's 2014–2022 LED streetlight transition document key structural shortcomings that motivate **SNO. 53**:
- **Initial Contractor Termination (May 2018):** NMC terminated its first private contractor (*JK Solutions Inc.*) after only **565 of 26,712** assigned streetlights were replaced.
- **Zonal ESCO Pivot & Automated Dimming (2019–2021):** Decentralized zonal agencies cut electricity bills via **40% dimming after 10:00 PM** and **50% past midnight**, but triggered citizen complaints of dark inner lanes, maintenance backlogs, and Bombay High Court PIL scrutiny over lux shortfalls.

Our homogeneous 8-year **NASA Black Marble Collection 002 (`VNP46A4.002`)** stack independently corroborates this timeline:

| Year | Citywide Mean NTL | Built-Up Mean NTL (`NDVI<0.20`) | Built-Up Uniformity (`1-Gini`) | Water Mean NTL | Block Flux Err (%) | Civic / Operational Context |
|---:|---:|---:|---:|---:|---:|---|
| **2018** | 140.23 | 333.52 | 0.215 | 6.03 | 0.310% | Pre-ESCO sodium baseline; May 2018 contract termination |
| **2019** | 125.59 | 290.05 | 0.233 | 4.99 | 0.306% | Zonal ESCO LED rollout & automated midnight dimming begins |
| **2020** | 113.94 | 256.43 | 0.244 | 4.33 | 0.297% | COVID-19 lockdown trough (`-23.1%` vs 2018) + O&M backlog |
| **2021** | 119.12 | 263.56 | 0.248 | 4.45 | 0.298% | Gradual recovery; persistent inner-zone dark spots |
| **2022** | 136.36 | 301.56 | 0.244 | 5.00 | 0.301% | Post-COVID rebound, outer-ring growth |
| **2023** | 153.67 | 338.89 | 0.242 | 5.62 | 0.308% | Surpasses 2018 pre-COVID peak (`+1.6%` vs 2018) |
| **2024** | 170.25 | 375.96 | 0.243 | 6.03 | 0.308% | Accelerated corridor expansion (`+12.7%` vs 2018) |
| **2025** | **185.21** | **416.46** | 0.241 | 6.37 | **0.299%** | **+24.9% above 2018**; inner-zone neglect still persists |

![Nagpur 8-Year Nightscape Timeline (2018–2025)](../figures/nagpur_timeline_2018_2025.png)

---

# 3. Streetlight Trend Map, Zone Deficit Index (SPMDI) & Dark-Spot Register

## 3.1 Pixel-Wise OLS Trend (2018–2025) & SPMDI Deficit Index (0–100)
Pixel-wise OLS regression ($\hat{y}_t = \alpha + \beta t$, two-sided Student-$t$ test at $p < 0.10$) shows **55.7%** of Nagpur's built-up area brightened (`44.6%` statistically significant), while **14.9%** darkened—concentrated in **Gandhibagh (37.2%)**, **Mangalwari (35.6%)**, and **Hanuman Nagar (35.0%)**.

![Nagpur 2018–2025 Pixel-Wise Streetlight Trend Map](../figures/nagpur_streetlight_trend_map.png)

The **Streetlight Provisioning & Maintenance Deficit Index (SPMDI, 0–100)** weights **30% Chronic Dark Share + 25% Sustained Decline Share + 20% Intra-Zone Gini Inequality + 25% Median Deficit Depth**:

| Neglect Rank | NMC Zone | Chronic Dark (%) | Declining (%) | Intra-Zone Gini | Median Deficit (%) | **SPMDI (0–100) ↓** | Severity Tier |
|---:|---|---:|---:|---:|---:|---:|---|
| **1** | **Mangalwari (Z10)** | 46.5% | 35.6% | 0.713 | 82.9% | **71.8** | Critical Deficit |
| **2** | **Gandhibagh (Z6)** | 41.6% | 37.2% | 0.726 | 67.1% | **65.6** | Critical Deficit |
| **3** | **Hanuman Nagar (Z3)** | 38.3% | 35.0% | 0.707 | 49.5% | **58.2** | High Deficit |
| **4** | **Dhantoli (Z4)** | 33.2% | 10.0% | 0.723 | 68.0% | **53.9** | High Deficit |
| 5 | Ashi Nagar (Z9) | 23.1% | 12.3% | 0.679 | 22.3% | 36.1 | Moderate Deficit |
| 6 | Nehru Nagar (Z5) | 26.6% | 23.4% | 0.659 | 2.4% | 35.6 | Moderate Deficit |
| 7 | Lakadganj (Z8) | 28.6% | 12.3% | 0.663 | 0.0% | 33.5 | Low Deficit |
| 8 | Satranjipura (Z7) | 21.3% | 8.8% | 0.631 | 0.0% | 27.6 | Low Deficit |
| 9 | Laxmi Nagar (Z1) | 19.8% | 2.5% | 0.674 | 0.0% | 26.0 | Low Deficit |
| 10 | **Dharampeth (Z2)** | 16.4% | 3.2% | 0.661 | 0.0% | **23.8** | Low Deficit |

![NMC Zone Streetlight Provisioning & Maintenance Deficit Index (SPMDI)](../figures/nagpur_spmdi_ward_negligence.png)

## 3.2 SNO. 53 Phase-1 Dark-Spot Register & 5.0 m ISRO LISS-4 Street Zooms
![Citywide 24 m HD-NTL & SNO. 53 Top-20 Dark-Spot Overlay](../figures/nagpur_darkspots_overview.png)

![5.0 m ISRO LISS-4 Street-Level Engineering Zooms](../figures/nagpur_liss4_5_8m_priority_zooms.png)

---

# 4. Road-Safety Audit: Traffic Police Blackspots × Streetlight Presence (2018–2025)

Evaluating 500 m buffers around **10 geocoded official Nagpur Traffic Police blackspots** vs. **9 central arterial control squares** across 2018–2025:
- **5 Remediated / Brightening Blackspots:** **MIDC Hingna / IC Square (`+181.5%`)**, **Wadi / 8th Mile (`+116.8%`, `3.1%` dark)**, **Khapri Naka (`+50.6%`)**, **Kalamna Market (`+34.9%`)**, and **Bhandewadi/Pardi (`+12.7%`)**—coinciding with Nagpur's road fatality drop from **345 (2024) to 270 (2025)**.
- **4 Darkening Blackspots (Urgent Phase-1 Solar High-Mast Targets):** **Hingna T-Point (`-31.4%`, `25.0%` dark)**, **Indora Chowk (`-24.4%`)**, **Dighori Naka (`-16.5%`)**, and **Mankapur Square (`-14.7%`, `50.0%` under-lit built-up)**.
- **Honest Statistical Test:** Blackspots brightened at less than half the rate of central control intersections (`+17.9` vs `+37.6 NTL/yr`, Mann-Whitney slope $p = 0.131$; median NTL $p = 0.206$). Disaggregating crash logs into **nighttime-only vs. daytime crashes** is recommended to isolate pure visibility effects.

![Nagpur Accident Blackspot & Streetlight Correlation Audit](../figures/nagpur_accident_lighting_correlation.png)

---

# 5. QGIS Deliverables & Operational Caveats

- **QGIS Vector Packages (`EPSG:4326`):** `geotiffs/nagpur_darkspot_priorities.gpkg` (`darkspot_polygons`, `darkspot_centroids`) and `geotiffs/nagpur_blackspots_audit.gpkg` (`blackspot_buffers_500m`, `blackspot_points`).
- **24 m Radiometry & Trend Stack (`EPSG:32644`):** `nagpur_hd_ntl_24m_{2018..2025}.tif`, `nagpur_ntl_change_2018_2025_24m.tif`, `nagpur_ntl_trend_slope_24m.tif`, `nagpur_ntl_trend_class_24m.tif`, `nagpur_ndvi_24m.tif`, `nagpur_mndwi_24m.tif`, `nagpur_flux_residual_384m.tif`.
- **5.0 m ISRO LISS-4 Street-Navigation Stack (`EPSG:32644`):** `nagpur_isro_only_truecolor_5m.tif`, `nagpur_liss4_fcc_5_8m.tif`, `nagpur_liss4_ndvi_5_8m.tif`.
- **Audit CSVs:** `nagpur_darkspot_priorities.csv`, `nagpur_spmdi_negligence_index.csv`, `nagpur_zone_benchmark.csv`, `nagpur_blackspot_lighting_audit.csv`, `nagpur_timeline_2018_2025.csv`, `nagpur_1city_vs_4city_ablation.csv`, `nagpur_metrics.csv`.
- **Phase-2 Monthly Monitoring Anchor:** `data/nagpur/blackmarble/VNP46A3_2026_11.tif` (`2026-11` monthly composite ready for post-deployment SLA verification).

### Honest Physical & Operational Caveats
1. **Neighborhood-Scale Granularity (24 m):** Identifies *under-lit neighborhoods, lanes, and corridors*, **not** individual broken lamp posts; must guide—never replace—ground electrical lux surveys.
2. **VIIRS Overpass (~1:30 AM) & Spectral Sensitivity:** Captures NMC's 40–50% post-midnight dimming and misses the ~450 nm blue peak of cool-white LEDs (VIIRS DNB spans 500–900 nm).
3. **Zone Boundary Proxy:** 10-zone SPMDI scores use Voronoi partitions around official zone centroids; swapping in NMC's 38-Prabhag shapefile upgrades the pipeline to exact ward boundaries.
