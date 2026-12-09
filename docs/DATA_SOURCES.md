# Data sources and provenance

Record the exact asset ID, version, access date and terms for every dataset used.
"check" = confirm the licence on the source page before submission and fill it in.

## Raster inputs (Google Earth Engine)

| layer | GEE asset ID | resolution | used for | terms / attribution | accessed |
|---|---|---|---|---|---|
| Sentinel-1 GRD (IW, VV/VH, dB) | `COPERNICUS/S1_GRD` | 10 m | pre/post inputs | Copernicus Sentinel data terms; credit "Contains modified Copernicus Sentinel data [year]" | |
| Copernicus DEM GLO-30 | `COPERNICUS/DEM/GLO30` (version used for all exports on 2026-12-09; GEE marks it deprecated, superseded by `COPERNICUS/DEM/GLO30_2024_1` — kept for consistency) | 30 m | DEM, slope | check | 2026-12-09 |
| MERIT Hydro (HAND) | `MERIT/Hydro/v1_0_1`, band `hnd` | ~90 m | HAND | check (non-commercial licence) | |
| JRC Global Surface Water v1.4 | `JRC/GSW1_4/GlobalSurfaceWater`, band `occurrence` | 30 m | permanent-water label, input set E | check; cite Pekel et al. 2016 | |
| ESA WorldCover 2021 | `ESA/WorldCover/v200` | 10 m | urban/open strata (evaluation only) | CC BY 4.0; cite Zanaga et al. 2022 | |
| CHIRPS daily | `UCSB-CHG/CHIRPS/DAILY` | ~5.5 km | screening pre images, descriptive stats | check; cite Funk et al. 2015 | |
| Sentinel-2 SR | `COPERNICUS/S2_SR_HARMONIZED` | 10 m | visual QA of labels only | Copernicus Sentinel data terms | |

## Flood labels (vector)

One row per AOI lives in `configs/events.csv` (`label_source`, `label_sensor`, `label_url`).
Per downloaded product, record here:

| aoi_id | product title | provider | image sensor + date | file name | licence | accessed |
|---|---|---|---|---|---|---|
| | | | | | | |

Providers: UNOSAT via the Humanitarian Data Exchange (HDX), Sentinel Asia, International
Charter Space and Major Disasters, GISTDA.

Selection rules (Phase 1):
1. Water extent derived from a **single-date Sentinel-1** image (other sensors or cumulative multi-date maps are excluded).
2. The product's analysed-area polygon is available or can be reconstructed (pixels outside = ignore 255).
3. Image date within ±1 day of an S1 scene in `COPERNICUS/S1_GRD`.

Known caveat: S1-derived labels underestimate flooding among buildings (radar double bounce),
so urban results are evaluated against labels that are themselves incomplete.
