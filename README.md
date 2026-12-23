# sea-flood-3class

Code for the research report **"Flood mapping from Sentinel-1 radar images with deep learning in Southeast Asia"**
(Applied Deep Learning, EC521, 2026).

Each Sentinel-1 pixel is classified as **other land (0)**, **permanent water (1)** or **flood (2)**
(255 = ignore). Two CNNs (U-Net and DeepLabV3+, both with a ResNet34 encoder) are compared with a
per-pixel Random Forest and threshold methods (Otsu, change detection). Models are evaluated by
leave-one-landscape-out cross-validation (10 groups) on a training pool from Thailand, Laos,
Malaysia and Indonesia, and once on a test set locked in advance (10 areas in Thailand, the
Philippines, Vietnam and Myanmar, with new events and label providers). XAI: grouped permutation
importance, occlusion, Integrated Gradients + SmoothGrad with sanity checks, and TreeSHAP for the
Random Forest.

Every design decision, with its date and whether it was made before or after the test was opened,
is in `docs/DESIGN_DECISIONS.md` (rows 41–55 cover the reported experiment).

## Repository layout

```
configs/
  config.yaml            every parameter (single source of truth)
  events.csv             v1 event catalog (pool AOIs)
  events_v2.csv          v2 catalog: pool + locked test AOIs, label sources, dates
gee/                     Google Earth Engine: Sentinel-1 availability check, export of input stacks
src/
  data/                  windows, label rasteriser, patches, features, dataset/augmentation
  train/                 losses (weighted CE + Lovász-softmax), grouped CV training loop
  eval/                  metrics (confusion matrices, F2, IoU, ROC/PR, calibration)
  utils/                 config/catalog loaders, seeding
scripts/                 numbered pipeline steps (see below)
tests/                   pytest checks, one file per phase (synthetic data, no Drive needed)
notebooks/00_setup_colab.ipynb   Colab session setup (Drive mount, repo clone, GEE auth)
docs/                    DESIGN_DECISIONS, DATA_SOURCES, EVALUATION_PLAN, GENAI_USAGE
data/, outputs/          not versioned (on Google Drive; see data/README.md)
```

## Pipeline and where each result appears in the report

| step | command | output | report |
|---|---|---|---|
| 1. Sentinel-1 scenes per AOI | `python gee/00_check_s1_availability.py --project <GEE-ID> --events configs/events_v2.csv` | `outputs/s1_availability_v2.csv` | 3.1, 3.4 |
| 2. Export input stacks | `python gee/02_export_windows.py --project <GEE-ID> --start` (v2 test: see the script's docstring) | GeoTIFF per window on Drive | 3.1, 3.4 |
| 3. Labels (3 classes) | `python scripts/02b_make_labels.py` (`--events configs/events_v2.csv --tag _v2test` for the test) | `<window>_label.tif` | 3.3 |
| 4. Patches + statistics | `python scripts/04_make_patches.py` (`--tag _v2test`) | `data/patches*/…npz`, class counts | 3.5, 3.6 |
| 5. Catalog and CV groups | `python scripts/11_catalog_v2.py` | `outputs/catalog_v2_groups.csv` | 3.2 |
| 6. Cross-validation | `python scripts/12_cv_v2.py folds`; `train --set B`/`--set D`; `train --set D --arch deeplabv3plus`; `summary` | out-of-fold histograms, `history.csv` | 4.1, 4.2 |
| 7. Tuning (held-out decision) | `python scripts/15_tune.py tune`; `cv`; `decide` | `best_params.json`, `decision.json` | 3.7 |
| 8. Final models (lock) | `python scripts/12_cv_v2.py final --set D --seed 42` (repeat for 1337, 2026, 2718, 3141; and `--arch deeplabv3plus`) | `LOCK.json` (epochs, threshold, time stamp) | 3.7 |
| 9. Test, opened once | `python scripts/13_test_v2.py --set D` | `test_v2_D_*.csv`, histograms | 4.3–4.6 |
| 10. Baselines | `python scripts/14_baselines_v2.py cv`; `test`; `seeds` | `baselines_v2_*.csv` | 4.2, 4.3 |
| 11. Report figures/tables | `python scripts/16_report_figures.py` | `outputs/report/fig_*.png`, `tab_*.csv` | Ch. 4 figures, 4.7 |
| 12. XAI | `python scripts/17_xai.py` then `python scripts/17_xai.py --rf --reuse-perm` | `outputs/report/xai/` | 4.8 |

Scripts `05`–`10` are the earlier v1 protocol (one event-based split), kept for the record;
`15_tune_optuna.py` is an alternative tuning script; the reported tuning (DESIGN row 50) used `15_tune.py`.
The report uses scripts `11`–`17`.

## Running it

Colab (GPU, the environment used for the reported results):

1. Open `notebooks/00_setup_colab.ipynb`, choose a GPU runtime, run all cells. The GitHub token is read
   from Colab Secrets (`GH_TOKEN`), never typed into a cell. Earth Engine runs under the user's own project.
2. Run the steps above in order. Long steps (6, 8, 12) resume where they stopped after a disconnect.
3. End every session with `drive.flush_and_unmount()`.

Local checks (no data needed):

```bash
pip install -r requirements.txt
pytest -q                 # synthetic-data tests of every phase (the 9k test takes ~10 min on CPU)
```

## Reproducibility

- Parameters: `configs/config.yaml`; AOIs, dates and label URLs: `configs/events_v2.csv`.
- Splits are by landscape group (windows < 50 km apart are always in the same group); the test AOIs
  are ≥ 50 km from every pool AOI and were fixed before any v2 training.
- Seeds: 42 for CV; 42, 1337, 2026, 2718, 3141 for the final models (`src/utils/seed.py` seeds Python,
  NumPy and PyTorch with deterministic cuDNN). Test results are mean ± SD over the five seeds.
- `LOCK.json` stores the epoch count, threshold and time stamp before the test is read;
  `13_test_v2.py` refuses to re-open the test with different locks.
- Known limits (report 5.3): resumed folds are not bit-identical; folds 8 and 9 of set D were retrained;
  the Optuna study database was partly lost and recovered from the run log.

## Data

Input data are not in the repository. Sentinel-1, Copernicus DEM, MERIT Hydro HAND, JRC Global Surface
Water, CHIRPS and ESA WorldCover are read through Google Earth Engine; flood labels come from UNOSAT,
GISTDA, PhilSA, Copernicus EMS, AIT and Sentinel Asia. Sources, licences and links: `docs/DATA_SOURCES.md`.

## Generative AI

Claude (Anthropic) was used for code, analysis and drafting; every use and how it was checked is
logged in `docs/GENAI_USAGE.md`.
