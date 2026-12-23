# Generative AI usage log

Kept for the course GenAI policy (EUR AI Usage Guidelines): every use is listed with what
the tool produced and how the author verified it. Add a row whenever GenAI is used.
The final report cites this log in its methods / acknowledgements section.

Tool: Claude (Anthropic), model Claude Opus 5.5, via claude.ai.

| date | phase | task | what the tool produced | how it was verified by the author | status |
|---|---|---|---|---|---|
| 2026-11/12 | literature | Summaries and comparisons of data and methods in ~22 papers in the reading list | Thai-language comparison notes; sheet entries | Checked against the PDFs (tables, figures, numbers) | in progress |
| 2026-12 | literature | Journal quartile check (SJR vs JCR) for the reading list | Quartile table | Re-check on scimagojr.com / JCR before citing | to verify |
| 2026-12-07 | design | Research plan, input ablation design, 13-day roadmap | Plan text | Reviewed against course instructions and supervisor feedback | to verify |
| 2026-12-07 | data | Candidate flood events in SEA with label sources and dates | `configs/events.csv` (status = candidate / to_search) | Every row verified at the source in Phase 1 before use | to verify |
| 2026-12-07 | code | Repository scaffold, config, catalog checks, env check, GEE availability script, Colab notebook | Files in this repository (Phase 0) | Code read, run, and tests passed by the author | to verify |
| 2026-12-07/08 | data | Phase 1 catalog edits, Phase 2 window planning, GEE export, label builder, QA statistics; design reviewed against an external critique (docs/DESIGN_DECISIONS.md) | Code in gee/, src/data/, scripts/, tests/ | 18 unit tests; dry-run and visual QA of stacks/labels by the author before use | to verify |
| 2026-12-09/10 | code | v1 phases 3–8: patches, baselines, U-Net training, evaluation, diagnostics, blind visual check page | Code in scripts/04–10, src/, tests/ | Unit tests per phase; runs in Colab; visual check of every window by the author | to verify |
| 2026-12-12/13 | data, design | v2 protocol: new catalog (pool + locked test), landscape CV groups, v2 test export, label source per AOI (DESIGN rows 28–46) | `configs/events_v2.csv`, scripts/11–12, gee/ | Label products, dates and S1 scenes looked up at the providers and in GEE | to verify |
| 2026-12-15/19 | code, analysis | Grouped 10-fold CV, final models (5 seeds), locked test, v2 baselines, tuning, DeepLabV3+ comparison (DESIGN rows 47–53) | scripts/12–16, src/train/ | Unit tests; every reported number taken from Colab run outputs; decisions logged before the test was opened | to verify |
| 2026-12-21 | code, analysis | XAI for the CNNs and the Random Forest (DESIGN rows 54–55) | scripts/17_xai.py, tests/test_phase9k.py | Smoke tests; RF refit reproduced the reported test F2 (0.6802); permutation base F2 matched the test values | to verify |
| 2026-12-21/23 | report | Draft of all report chapters (Thai) and the English abstract; equations, tables, figure captions; APA 7 reference list | Report text | Numbers compared with the CSV outputs (e.g. baseline IoU/recall/precision recomputed from `outputs/baselines_v2_test.csv` in Colab); DOIs checked against Crossref; text read and revised by the author | to verify |
| 2026-12-23 | code | README rewritten for submission (pipeline and script-to-report map); citation fix in `src/train/losses.py` | README.md, losses.py | Read by the author | to verify |

Rules followed:
- No GenAI-generated number, citation or quotation enters the report without checking the primary source.
- Code produced with GenAI is run and tested; results come only from executed code.
