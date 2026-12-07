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

Rules followed:
- No GenAI-generated number, citation or quotation enters the report without checking the primary source.
- Code produced with GenAI is run and tested; results come only from executed code.
