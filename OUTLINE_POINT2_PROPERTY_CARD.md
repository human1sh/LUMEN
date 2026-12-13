# Project Outline: NMC Property Card — Aadhaar-Like Unique Property ID & Footprint Registry (Point 2)

> **Goal:** Build an end-to-end geospatial + record-linkage pipeline for the Nagpur Municipal Corporation (NMC) to assign a unique, Aadhaar-like **Property Card ID (UPID)** to every property, enabling accurate property counting, ownership rollup, and detection of unassessed/unmapped structures.

---

## 1. Core Problem & Technical Framing
Unlike Point 1 (`10_NMC_LUMEN`, continuous nighttime radiance super-resolution), Point 2 is a **discrete object/parcel problem** combining:
1. **Building Footprint & Parcel Extraction** (Computer Vision / Instance Segmentation).
2. **Spatial-Tabular Record Linkage** (linking physical roof polygons to NMC Property Tax / City Survey `CTS` / Bhulekh records).
3. **Unique Property Card Generation & Counting** (1-to-1 or 1-to-many unit-to-parcel mapping to count properties per owner/zone).

### Critical Resolution Constraint (Honest Scope)
- **ISRO LISS-3 (24 m) and LISS-4 (5.0 m) are NOT sufficient alone** to separate individual houses/tenements in dense Nagpur zones (e.g., Gandhibagh, Mangalwari, Mahal).
- **Recommended Hybrid Strategy:**
  - **Sub-meter optical base:** Municipal drone orthophotos, ISRO Cartosat-2S/3 (0.28–1.0 m), or existing open building footprint datasets (Google Open Buildings / Microsoft Building Footprints / OSM) as the geometric layer.
  - **ISRO LISS-4 (5.0 m):** Used for **citywide built-up mask, recent construction/change detection**, and zone-level validation.
  - **Cadastral / Tax Layer (Essential):** NMC Property Tax Assessment CSV/GIS + Maharashtra Bhulekh / CTS (City Survey) parcel polygons.

---

## 2. Proposed Repository Structure
```text
NMC_PROPERTY_CARD/
├── main.py                      # CLI: ingest, segment, link, audit, export
├── configs/
│   └── nagpur_property.yaml     # CRS (EPSG:32644), NMC 10 zones, matching thresholds
├── data/
│   ├── raw/
│   │   ├── buildings/           # Open Buildings / Cartosat / Drone footprints
│   │   ├── cadastral/           # CTS / Ward / Zone boundary polygons
│   │   ├── liss4/               # ISRO LISS-4 5.0 m (change & built-up verification)
│   │   └── tax_records/         # NMC Property Tax / Assessment table (anonymized)
│   └── processed/
├── src/
│   ├── ingest.py                # Standardize CRS (EPSG:32644), clean geometries, normalize addresses
│   ├── footprint_model.py       # Building segmentation / refinement (e.g., SAM2 / U-Net++ / Mask R-CNN)
│   ├── change_detect.py         # LISS-4 multi-temporal built-up change vs. baseline footprints
│   ├── record_linkage.py        # Spatial join + fuzzy address/owner matching (footprints <-> tax IDs)
│   ├── upid_generator.py        # Deterministic UPID schema: NMC-Z{zone}-W{ward}-{cts}-{seq}
│   ├── analytics.py             # Property counts, single-vs-multi-property owner stats, unassessed flags
│   └── viz.py                   # Ward-level coverage maps, unmapped-structure heatmaps, sample cards
├── outputs/
│   ├── geotiffs_gpkg/           # nagpur_property_cards.gpkg, unassessed_buildings.gpkg
│   └── reports/                 # Zone-wise property count CSV, Executive Brief, sample Property Cards
└── tests/
```

---

## 3. Pipeline Stages (For Coding)

### Stage 1: Data Ingestion & Normalization (`src/ingest.py`)
- Reproject all vector/raster layers to `EPSG:32644` (UTM Zone 44N).
- Clean invalid polygons, filter non-building noise (area `< 12 m²` or extreme aspect ratios).
- Normalize NMC tax/survey tables (standardize ward numbers, owner names, address tokens).

### Stage 2: Building Footprint Extraction & Change Detection (`src/footprint_model.py`, `src/change_detect.py`)
- **Baseline:** Load/clip Open Buildings + OSM footprints to Nagpur municipal boundary.
- **Refinement (if sub-meter imagery available):** Run building instance segmentation to split merged roofs and capture new constructions.
- **LISS-4 Change Flagging:** Compute 5.0 m `NDVI` + spectral difference to flag newly built-up parcels missing from older footprint/tax registries.

### Stage 3: Spatial-Tabular Record Linkage (`src/record_linkage.py`)
- **Spatial Join:** Match building footprints to cadastral/CTS parcels (`within` / `largest_overlap`).
- **Entity Resolution:** Link geocoded tax records to parcels/buildings using spatial proximity + fuzzy string matching on ward/locality/plot number.
- **Classification of Every Structure:**
  - `MATCHED`: Footprint linked to active NMC tax/property record.
  - `UNASSESSED_CANDIDATE`: Physical building with no matching tax record (revenue leakage).
  - `MULTI_UNIT_BUILDING`: Single footprint/parcel containing multiple flats/apartments (1-to-many Property Cards).

### Stage 4: UPID & Property Card Schema (`src/upid_generator.py`)
Generate a deterministic **Unique Property ID (UPID)** and JSON/PDF **Property Card** per unit:
- `upid`: e.g., `NMC-Z06-W14-CTS1042-001`
- `geometry`: Polygon centroid (`lat, lon`) + footprint area (`m²`)
- `zone_ward`: NMC Zone (1–10) + Ward ID
- `ownership_type`: Residential / Commercial / Mixed / Govt
- `tax_status`: Assessed / Unassessed Candidate / Exempt
- `owner_property_count`: Count of properties linked to the same owner/entity (supports Akshay's *"किसके पास कितना है"* count requirement).

---

## 4. Validation & Success Metrics
1. **Footprint Precision / Recall / IoU** against manually verified sample blocks across dense (Gandhibagh) and sparse (MIHAN/outer) zones.
2. **Record Linkage Rate (%)**: Share of NMC tax records successfully geocoded and matched to a physical footprint/parcel.
3. **Audit Impact**: Count & estimated built-up area (`m²`) of `UNASSESSED_CANDIDATE` structures per NMC zone.
4. **Data Privacy & Governance Note**: Owner PII must remain masked/hashed in public/presentation outputs; only aggregated counts and anonymized sample cards are shown.

---

## 5. Implementation Milestones
- **M1 (Week 1):** Ingest Nagpur boundary, 10 NMC Zones, Open Buildings / OSM footprints, and LISS-4 5 m built-up mask → produce baseline structure count per zone.
- **M2 (Week 2):** Define UPID schema, build `record_linkage.py` with synthetic/sample tax records, and flag unassessed clusters.
- **M3 (Week 3):** Generate QGIS GeoPackage + sample digital Property Card mockups + Executive Presentation slides for NMC.
