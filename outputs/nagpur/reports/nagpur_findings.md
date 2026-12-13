# Nagpur Solar Streetlight & Nightscape Audit — Key Findings (2018–2025)

**Focus:** NMC 2026 Budget SNO. 53 — Citywide Solar Streetlight Transition & Road-Safety Dark-Spot Audit  
**Radiometry Engine:** LUMEN Physics-Guided U-Net (`24 m` ISRO ResourceSat-2A LISS-3 BOA + NASA Black Marble `VNP46A4.002`, 2018–2025)  
**Street-Navigation Layer:** ISRO ResourceSat-2A LISS-4 (`5.0 m`, `2026-11-14`, `100%` valid, `135.79 km²` unmixed impervious footprint)  
**Phase-2 Monthly Anchor:** NASA Black Marble `VNP46A3.002` (`2026-11`)

---

## 1. Zero-Shot 4-Pillar Validation (Nagpur Strictly Held Out)

| Method | Block Flux Err (%) ↓ | Water Leakage ↓ vs Bicubic | Urban Contrast ↑ | Built-Up AUC ↑ |
|---|---:|---:|---:|---:|
| Bicubic Upsampling | 0.823% | 0.0% | 2.08× | 0.799 |
| Optical-Index Disaggregation | 0.001% | 73.74% | 7.90× | 0.969 |
| LUMEN 1-City (Delhi → Nagpur) | 0.285% | **97.75%** | **9.06×** | 0.719 |
| **LUMEN 4-City (Delhi+Pune+Blr+Hyd → Nagpur)** | **0.223%** | 95.95% | 8.01× | **0.846** |

## 2. 8-Year Pure Collection-002 Trajectory (`2018 → 2025`)
- **Built-Up Mean HD-NTL:** `333.52` (2018) → `256.43` (2020 COVID + dimming trough, `-23.1%`) → `301.56` (2022) → `338.89` (2023) → `375.96` (2024) → **`416.46` (2025, `+24.9%` above 2018)**.
- **Flux Conservation Stability:** `0.297%–0.310%` across all 8 consecutive years.
- **Built-Up Trend Split:** `55.7%` brightening (`44.6%` statistically significant at $p < 0.10$), `29.3%` stable, `14.9%` darkening.

## 3. SNO. 53 Solar Streetlight & Road-Safety Highlights
- **Top-20 Phase-1 Dark-Spot Register:** `10.30 ha` of contiguous under-lit built-up pockets exported to `nagpur_darkspot_priorities.csv` & `.gpkg` (over half in **Zone 6: Gandhibagh**).
- **Zone Streetlight Deficit Index (SPMDI, 0–100):** Critical Deficit in **Mangalwari (`71.8`)** and **Gandhibagh (`65.6`)**; High Deficit in **Hanuman Nagar (`58.2`)** and **Dhantoli (`53.9`)**; Best Maintained in **Dharampeth (`23.8`)** and **Laxmi Nagar (`26.0`)**.
- **Road Safety (10 Official Traffic Police Blackspots):** 5 brightened strongly by 2025 (**MIDC Hingna `+181.5%`**, **Wadi `+116.8%`**, **Khapri Naka `+50.6%`**); **4 are still darkening** and require immediate Phase-1 solar high-mast upgrades: **Hingna T-Point (`-31.4%`)**, **Indora Chowk (`-24.4%`)**, **Dighori Naka (`-16.5%`)**, and **Mankapur Square (`-14.7%`, `50.0%` dark)**.
