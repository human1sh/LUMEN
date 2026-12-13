# UDYAN (Point 4) — NMC Gardens, Grounds & Vacant Developable Land Inventory

> **Full Name:** **UDYAN** (*Urban Development, Yard & Amenity Network*)  
> **Working Mode:** *"Code in English + Physics First"* — explain the physical intuition and requirements in plain English; the agent translates them into clean, modular Python/GIS code and explains the key equations.

---

## 1. Mission & Positioning
Build a standalone, end-to-end Earth Observation & GIS pipeline for the **Nagpur Municipal Corporation (NMC)** to map, classify, and rank **existing gardens/parks, open playgrounds, and vacant developable grounds** across all 10 NMC zones for **future urban development**—acting as NMC's **Step 1 Triage Engine** that cuts Town Planning field-survey effort by 80%+.

---

## 2. Exact Local Data & Reusable Assets (Ready Now)
Reuse Nagpur's sovereign ISRO stack already stored locally in `10_NMC_LUMEN`:
- **5.0 m ISRO LISS-4 MX70 (Green, Red, NIR):** `data/test/nagpur/liss4/processed/` (`L4_green_5_8m.tif`, `L4_red_5_8m.tif`, `L4_nir_5_8m.tif`, `4884 × 4704` px, `EPSG:32644`).
- **24 m ISRO LISS-3 BOA (Green, Red, NIR, SWIR `BAND5`):** `data/test/nagpur/raw/` & `data/test/nagpur/processed/` (provides SWIR for water masking and bare-soil/built-up separation).
- **8-Year NASA Black Marble (`2018–2025` + `Nov 2026`):** `data/ntl/nagpur_blackmarble/` (checks whether candidate open grounds stayed dark/unbuilt or experienced recent construction).
- **Nagpur Reference Constants (from `src/nmc_audit.py`):**
  - **CRS:** `EPSG:32644` (UTM Zone 44N)
  - **WGS84 BBox:** `(78.9752182, 21.0329736, 79.1988461, 21.2510022)`
  - **10 NMC Zones:** `NMC_ZONES` (Laxmi Nagar, Dharampeth, Hanuman Nagar, Dhantoli, Nehru Nagar, Gandhibagh, Satranjipura, Lakadganj, Ashi Nagar, Mangalwari).
- **Future Upgrade (Phase 2):** Once NMC's Bhoonidhi Government Entity indent is approved, swap/fuse 5.0 m LISS-4 with **Cartosat-3 (`1.1 m` MX / `0.28 m` PAN)** using COG windowed tiling.

---

## 3. Core Physics & Spectral Formulation
*(Important sensor fact: Neither LISS-4 nor LISS-3 has a Blue band—both have Green, Red, NIR, plus SWIR in LISS-3.)*

1. **Vegetation & Parks (`5.0 m` LISS-4):**
   - $\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ (manicured parks, lawns, urban tree canopy).
   - $\text{SAVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red} + 0.5} \times 1.5$ (separates sparse grass/grounds from bare soil).
2. **Water Masking (`24 m` LISS-3 SWIR resampled to `5.0 m`):**
   - $\text{MNDWI} = \frac{\text{Green} - \text{SWIR}}{\text{Green} + \text{SWIR}} > 0$ (masks Ambazari, Futala, Gorewada, Sonegaon so dry/shallow edges aren't flagged as developable grounds).
3. **Bare Soil Grounds vs. Flat Concrete Roofs (`5.0 m` NIR Texture + `24 m` SWIR):**
   - $\text{NDBI} = \frac{\text{SWIR} - \text{NIR}}{\text{SWIR} + \text{NIR}}$ (separates bare soil/open grounds from paved/built surfaces).
   - **GLCM Texture (entropy/homogeneity on `5.0 m` NIR):** Smooth open playgrounds & vacant plots have low spatial entropy, whereas dense residential rooftops have high edge/shadow entropy.
4. **Zone Equity & Development Suitability Score (`0–100`):**
   $$\text{Suitability} = 0.30\,\text{AreaRegularity} + 0.30\,\text{ZoneOpenSpaceDeficit} + 0.20\,\text{RoadAccess} + 0.20\,\text{TemporalStability}$$

---

## 4. Proposed Project Layout (New Repo / Subproject: `11_NMC_UDYAN`)
```text
11_NMC_UDYAN/
├── main.py                      # CLI: ingest, features, segment, cluster, rank, viz
├── configs/
│   └── nagpur_udyan.yaml        # EPSG:32644, thresholds, min area (1000 m²), weights
├── data/                        # Symlink/reference to Nagpur LISS-4 (5m) & LISS-3 (24m)
├── src/
│   ├── ingest.py                # Align 5m LISS-4 + 24m LISS-3 SWIR + VIIRS to EPSG:32644
│   ├── spectral_features.py     # NDVI, SAVI, MNDWI, NDBI, GLCM texture on 5m NIR
│   ├── segment_openspace.py     # 6-class LULC (Garden/Park, Open Ground, Built-Up, Water, Canopy, Agri)
│   ├── cluster_parcels.py       # Vectorize polygons, area/compactness filter, OSM road distance
│   ├── temporal_check.py        # 2018-2025 NTL/optical stability & encroachment alert
│   ├── suitability_rank.py      # Zone open-space deficit + Top-20 developable grounds register
│   └── viz.py                   # 5m zoom cards, zone deficit charts, NMC executive figures
├── outputs/
│   ├── geotiffs/                # nagpur_openspace_lulc_5m.tif, vacant_grounds_ranked.gpkg
│   └── reports/                 # Top-20 Developable Grounds CSV, NMC Executive Brief
└── tests/
```

---

## 5. Build Milestones
- **Step 1 (Ingest & Physics Features):** Align `5.0 m` LISS-4 + `24 m` LISS-3 SWIR over Nagpur (`EPSG:32644`) and compute `NDVI`, `SAVI`, `MNDWI`, `NDBI`, and `5.0 m` GLCM texture.
- **Step 2 (LULC Segmentation):** Seed & train an interpretable classifier (Random Forest / LightGBM) for the 6 municipal classes, validated against known Nagpur landmarks (Maharajbagh, Seminary Hills, Kasturchand Park, Reshimbagh Ground, Ambazari).
- **Step 3 (Parcel Vectorization & Ranking):** Extract clean polygons (`>= 1,000 m²` grounds, `>= 500 m²` pocket parks), compute zone open-space deficit across all 10 NMC zones, and export the Top-20 Developable Grounds `.gpkg`/`.csv` + 5.0 m zoom figures.
- **Step 4 (Tests & Presentation):** Add `pytest` suite + 1-click executive figures & brief for Akshay/NMC.
