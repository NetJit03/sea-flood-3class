# sea-flood-3class

Deep-learning segmentation of **flood water vs. permanent water vs. other land** from
Sentinel-1 pre/post-event SAR, trained and tested on multiple flood events in
Southeast Asia. One model (U-Net, ResNet34 encoder); the experiment varies the inputs
(ablation sets A–E) and compares against rule-based and Random-Forest baselines.

Applied Deep Learning research project. Deadline: 19 Dec 2026.

## Research question

Does adding a pre-event SAR image (and derived change / terrain / water-history layers)
to a post-event image improve the separation of flood water from permanent water across
unseen flood events in Southeast Asia, in open and in urban areas?

## Repository layout

```
configs/
  config.yaml          all parameters (single source of truth)
  events.csv           event catalog: one row per AOI, label source, dates, split
src/utils/             seed + config/catalog loaders and split-integrity checks
scripts/check_env.py   Phase 0 environment check
gee/                   Google Earth Engine scripts (export of S1, DEM, HAND, JRC, labels)
notebooks/             Colab notebooks, numbered by phase
tests/                 pytest checks (catalog integrity, seeding)
docs/
  DATA_SOURCES.md      provenance and terms of every dataset
  GENAI_USAGE.md       log of generative-AI use (course policy)
  PHASE0_CHECKLIST.md  manual setup steps
data/                  not versioned (see data/README.md)
outputs/               not versioned (figures, metrics, availability tables)
```

## Quick start (Colab)

1. Open `notebooks/00_setup_colab.ipynb` in Colab, select a T4 GPU runtime.
2. Set `REPO_URL` and `GEE_PROJECT`, run all cells.
3. The environment check must end with `PHASE 0 CHECK: PASS`.

Local:

```bash
pip install -r requirements.txt
python scripts/check_env.py
pytest -q
earthengine authenticate
python gee/00_check_s1_availability.py --project YOUR-GEE-PROJECT-ID
```

## Classes

| value | class |
|---|---|
| 0 | other |
| 1 | permanent water (JRC occurrence ≥ 80 %) |
| 2 | flood (label water and not permanent) |
| 255 | ignore (outside the label product's analysed extent) |

## Input ablation sets

| set | bands |
|---|---|
| A | post VV, VH |
| B | A + pre VV, VH |
| C | B + post−pre difference VV, VH |
| D | C + DEM, HAND, slope |
| E | D + JRC occurrence |

## Reproducibility

- Every parameter lives in `configs/config.yaml`; every AOI, date and label URL in `configs/events.csv`.
- Data split is by flood event (`event_id`); `pytest` fails if one event is spread over two splits.
- Seeds: 42, 1337, 2026 (v1); v2 final models: 42, 1337, 2026, 2718, 3141 (DESIGN row 51). `src/utils/seed.py` seeds Python, NumPy and PyTorch (deterministic cuDNN).
- Exact package versions are frozen in `requirements-lock.txt` at the end of the project.

## Phase status

| phase | content | status |
|---|---|---|
| 0 | setup, config, catalog, env check | done |
| 1 | label inventory | done |
| 2 | GEE export | running |
| 3 | QA, patches, split, descriptive stats | scripts ready |
| 4 | baselines (Otsu global/local, change threshold, RF) | scripts ready |
| 5 | U-Net ablation A–E, seeds, learning curve | scripts ready |
| 6 | evaluation (val/test, strata, ROC, JRC sensitivity, figures) | scripts ready |
| 7 | XAI (permutation importance, Seg-Grad-CAM) | scripts ready |
| 8 | report | – |
| 9 | reproducibility package | – |

## Generative AI

See `docs/GENAI_USAGE.md`.
