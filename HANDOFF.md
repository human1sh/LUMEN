# Session Handoff Checkpoint

## Current State
- **Active Phase**: Phase 2 Complete for `10_NMC_LUMEN` (Point 1) / Ready for Point 4 (`UDYAN`) kickoff in new thread
- **Last Verified Commit / Command**: `a02f80f` on `human1sh/LUMEN` (`main`, private) | `pytest -q` -> **30 passed, 0 failed**

## Completed
- [x] **Repo Reframed & Cleaned**: Organized `data/train/` (`pune`, `bengaluru`, `hyderabad`), `data/test/nagpur/`, `data/ntl/` (`all_india/2022_MosaickData.tif` + `nagpur_blackmarble/`), flattened `outputs/`, moved reference PDFs to `docs/references/`, removed `isro_train`, stale 2018–2021 `MosaickData` files, and stray files.
- [x] **Roadway Isolation & GT Verification Implemented**: Added [src/road_isolation.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/road_isolation.py), `road_isolation` CLI stage in [main.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/main.py), and [tests/test_road_isolation.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/tests/test_road_isolation.py). Pulled `33,873` Nagpur road centerlines to `data/test/nagpur/processed/nagpur_osm_roads.gpkg` and ran `python3 main.py road_isolation` -> `outputs/reports/nagpur_road_isolation_summary.json` (`89.28%` lit-road recall, `8.28x` road/green-water contrast).
- [x] **NMC Cartosat-3 Data Brief**: Updated and compiled [outputs/reports/NMC_Cartosat3_Data_Request_Brief.tex](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/outputs/reports/NMC_Cartosat3_Data_Request_Brief.tex) -> `.pdf` (Cartosat-3 PAN/MX only; SAR removed now that road centerlines are available).
- [x] **60-Page Feynman Guide**: Created and compiled [docs/feynman_guide/LUMEN_Feynman_Guide.tex](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/docs/feynman_guide/LUMEN_Feynman_Guide.tex) -> `LUMEN_Feynman_Guide.pdf` (`60 pages`, `29 MB`).
- [x] **Stage 2 (`24 m -> 4.8 m`) LISS-4 + OSM Fusion**: Added [src/stage2_liss4_fusion.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/stage2_liss4_fusion.py) (`liss4_fusion` stage) with LISS-3 SWIR `MNDWI` inheritance and avenue tree canopy-occlusion guard (`134,223` road px protected), achieving **`0.000013%` block flux error** and **`39.13x` road/non-emit contrast** at `4.8 m` (`5040 x 4880`).
- [x] **Graph-Theoretic Street Criticality & QField Export**: Added [src/street_priority.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/street_priority.py) (`street_priority` stage) scoring all `33,873` Nagpur segments (`218` named corridors) via NetworkX betweenness + junctions + blackspot proximity, exporting [nagpur_dark_streets_ranked.csv](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/outputs/reports/nagpur_dark_streets_ranked.csv) and [nagpur_street_audit_qfield.gpkg](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/outputs/geotiffs/nagpur_street_audit_qfield.gpkg) (`6,755` Critical/High segments).
- [x] **Imbalance-Aware EO Fine-Tuning & CI**: Added `w_tail_imbalance` in [src/physics.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/physics.py) + `WeightedRandomSampler` in [src/train_multicity.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/train_multicity.py), improving zero-shot Nagpur flux error (`0.285% -> 0.151%`) and built-up AUC (`0.719 -> 0.899`), plus `.github/workflows/ci.yml`.
- [x] **Point 2 & Point 4 Outlines**: Drafted Point 2 (`REKHA`/`PRISM`) and Point 4 (`UDYAN`/`TERRA`); `11_UDYAN` is scaffolded as a sibling directory.

## Next Steps (Ordered)
1. **Continue Point 4 (`UDYAN`) in `../11_UDYAN/`** and verify its end-to-end pipeline and tests.
2. **Optional Point 1 Upgrades (once NMC data arrives)**: Re-run `python main.py road_isolation --roads-vector <nmc_roads.gpkg> --poles-csv <nmc_poles.csv>` to validate against NMC's official road GIS and streetlight pole inventory.
3. **Verification check**: Run `pytest -q` in `10_NMC_LUMEN` if any shared config/module is touched.

## Blockers / Constraints
- **ISRO Bhoonidhi Open STAC**: Only exposes `CartoSat-1_PAN_CartoDEM_30m` to standard accounts; `Cartosat-3` (`0.28 m`) requires an **NMC Government Entity (GE)** indent via `bhoonidhi.nrsc.gov.in`.
- **Sensor Spectral Constraint**: Neither LISS-4 nor LISS-3 has a Blue band—use `NDVI`, `SAVI`, `MNDWI`, `NDBI` (`SWIR - NIR`), and `5.0 m` NIR GLCM texture for Point 4 (`UDYAN`).
- **Overpass API**: `overpass-api.de` returned `HTTP 502`; [src/road_isolation.py](file:///home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/10_NMC_LUMEN/src/road_isolation.py) now falls back across Overpass mirrors and caches `nagpur_osm_roads.gpkg` locally.
- **Browser Webview**: Blocks `file://` URLs (`ERR_DISALLOWED_URL`); serve via `localhost` if PDF preview in browser pane is needed.
