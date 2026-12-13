# Project Outline: NMC Available Grounds, Gardens & Vacant Developable Land Inventory (Point 4)

> **Goal:** Build an end-to-end Earth Observation & GIS pipeline for the Nagpur Municipal Corporation (NMC) to map, classify, and rank **existing gardens/parks, open playgrounds, and vacant developable grounds** across all 10 NMC zones for **future urban development**.

---

## 1. Core Problem & Technical Framing
Unlike Point 1 (nighttime radiance super-resolution) and Point 2 (sub-meter building/owner registry), Point 4 is a **multi-spectral Land-Use / Land-Cover (LULC) segmentation and parcel-suitability ranking** problem:
1. **Multi-Class Open-Space Segmentation:** Distinguish *manicured gardens/parks*, *bare/open playgrounds & grounds*, *vacant developable land*, *water bodies*, *dense built-up*, and *agricultural/forest buffers*.
2. **Temporal Stability & Encroachment Check:** Verify whether an open ground has remained vacant over multiple years (2018–2026) or is undergoing active encroachment/construction.
3. **Development Suitability & Equity Scoring:** Rank vacant grounds by size, connectivity, zone-level green/open-space deficit, and Development Plan (DP) constraints.

### Resolution & Sensor Fit (Immediate Readiness)
- **ISRO LISS-4 MX70 (5.0 m, G/R/NIR)** + **ISRO LISS-3 BOA (24 m, G/R/NIR/SWIR)** are **well-suited** for this task!
- Large open grounds, gardens, and developable plots (typically `> 500–1,000 m²`, i.e., `20+` LISS-4 pixels) are cleanly resolvable at 5.0 m, with LISS-3 SWIR providing reliable water (`MNDWI`) and bare-soil/moisture separation.
- **Reuse from `10_NMC_LUMEN`:** Nagpur's `EPSG:32644` AOI, pre-cropped LISS-4 (5.0 m) & LISS-3 (24 m) bands, and 10 NMC Zone definitions can be directly reused.

---

## 2. Proposed Repository Structure
```text
NMC_OPEN_SPACES/
├── main.py                      # CLI: ingest, features, segment, postprocess, rank, viz
├── configs/
│   └── nagpur_openspace.yaml    # Spectral thresholds, min parcel area, suitability weights
├── data/
│   ├── raw/
│   │   ├── liss4/               # ISRO LISS-4 5.0 m (G, R, NIR) - multi-date if available
│   │   ├── liss3/               # ISRO LISS-3 24 m (G, R, NIR, SWIR)
│   │   └── gis/                 # NMC Zone/Ward boundaries, OSM parks/roads, DP reservations
│   └── processed/
├── src/
│   ├── ingest.py                # Align LISS-4 (5m) & LISS-3 SWIR (24m->5m) to EPSG:32644
│   ├── spectral_features.py     # Compute NDVI, SAVI, MNDWI, BSI (Bare Soil Index), GLCM texture
│   ├── segment_openspace.py     # Semantic segmentation (LightGBM/RF pixel+texture + U-Net option)
│   ├── cluster_parcels.py       # Connected-component vectorization, min-area filter, road access
│   ├── encroachment_check.py    # Multi-year NDVI/NDBI/NTL check to flag shrinking open grounds
│   ├── suitability_rank.py      # Score & rank vacant grounds for future NMC development
│   └── viz.py                   # Zone-wise open-space maps, Top-20 developable sites, 5m zooms
├── outputs/
│   ├── geotiffs_gpkg/           # nagpur_openspace_lulc_5m.tif, vacant_grounds_ranked.gpkg
│   └── reports/                 # Zone open-space deficit CSV, Top-20 Developable Sites PDF
└── tests/
```

---

## 3. Pipeline Stages (For Coding)

### Stage 1: Multi-Spectral & Texture Feature Engineering (`src/spectral_features.py`)
At **5.0 m** (LISS-4) + resampled **SWIR** (LISS-3):
- `NDVI` = `(NIR - Red) / (NIR + Red)` → separates vegetated gardens/parks from bare grounds.
- `SAVI` (Soil-Adjusted Vegetation Index) → separates sparse grass/shrubs from bare soil.
- `MNDWI` = `(Green - SWIR) / (Green + SWIR)` → masks lakes/water bodies (Ambazari, Futala, Gorewada, Sonegaon) so dry lakebeds aren't misclassified as developable grounds.
- `BSI` / `NDBI` (Bare Soil / Built-up Index) + **GLCM Texture** (entropy/homogeneity on 5 m NIR) → separates **smooth open grounds/vacant plots** from **textured rooftops/dense built-up**.

### Stage 2: Land-Use Classification (`src/segment_openspace.py`)
Classify every 5.0 m pixel into **6 municipal classes**:
1. `GARDEN_PARK` (high `NDVI`, low texture, within urban core)
2. `OPEN_GROUND_VACANT` (low-to-moderate `NDVI`, low GLCM texture, `MNDWI < 0`, non-roof)
3. `BUILT_UP` (high texture / NDBI / high NTL)
4. `WATER` (`MNDWI > 0`)
5. `DENSE_CANOPY_FOREST` (very high `NDVI`, high canopy texture—protected green cover)
6. `AGRICULTURE_PERIURBAN` (large peripheral fields outside core urban wards)

*Modeling path:* Start with a fast, interpretable **Pixel + Neighborhood Texture Classifier (Random Forest / LightGBM)** seeded by OSM parks/water/buildings, then optionally upgrade to a **5 m U-Net** if labeled polygons are expanded.

### Stage 3: Parcel Vectorization & Filtering (`src/cluster_parcels.py`)
- Convert `GARDEN_PARK` and `OPEN_GROUND_VACANT` masks into clean polygons (`rasterio.features.shapes` + morphological closing).
- Filter out narrow road medians and tiny slivers (`area >= 1,000 m²` for grounds, `>= 500 m²` for pocket parks; compactness/width check).
- Snap/cross-reference against OSM `leisure=park`/`pitch` and NMC road network to compute **nearest arterial road distance (m)**.

### Stage 4: Suitability & Zone Equity Ranking (`src/suitability_rank.py`)
Compute per-zone **Open-Space Deficit** (`m²` of park/ground per capita or % of built-up area) and score each vacant ground (`0–100`):
- **Area & Shape Regularity (30%)**: Contiguous, regular geometry suitable for civic/recreation/infra projects.
- **Zone Open-Space Deficit (30%)**: Higher priority for dense, park-starved zones (e.g., Gandhibagh, Satranjipura, Mangalwari).
- **Road Accessibility (20%)**: Proximity to major/arterial roads.
- **Temporal Stability / Low Encroachment Risk (20%)**: Verified open across multi-year imagery.

---

## 4. Validation & Success Metrics
1. **Per-Class IoU & F1 Score** (especially `GARDEN_PARK` vs. `OPEN_GROUND_VACANT` vs. `BUILT_UP`) on held-out Nagpur validation grids.
2. **Ground-Truth Cross-Check**: Precision against known NMC gardens (e.g., Maharajbagh, Seminary Hills, Ambazari Garden, Kasturchand Park, Reshimbagh Ground).
3. **Actionable Output**: Ranked Top-20 / Top-50 **Vacant Developable Grounds Register** (`.gpkg` + `.csv` with GPS centroids, area in ha/m², zone, and 5.0 m LISS-4 visual verification cutouts).

---

## 5. Implementation Milestones
- **M1 (Week 1):** Reuse Nagpur LISS-4 (5 m) + LISS-3 (24 m) stack; compute `NDVI`, `SAVI`, `MNDWI`, `NDBI`, and GLCM texture layers.
- **M2 (Week 2):** Train/validate 6-class LULC classifier using OSM + manual seed polygons; export clean `GARDEN_PARK` and `OPEN_GROUND_VACANT` polygons.
- **M3 (Week 3):** Run zone-level open-space equity audit + Top-20 Developable Grounds ranking + 5.0 m zoom figures and NMC presentation deck.
