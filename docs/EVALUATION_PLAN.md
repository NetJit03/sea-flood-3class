# Evaluation plan (Phase 6) – required breakdowns

All metrics on val and test separately; never on train windows (their flood prevalence is inflated on purpose).

1. Overall: IoU, F1, precision, recall per class; 3x3 and 2x2 (flood vs not-flood) confusion matrices; one-vs-rest ROC.
2. Per AOI and per storm group.
3. Per label-quality tier: analyst_unosat | analyst_ait | auto_fpm.
4. Class "other": (a) all evaluated pixels, (b) analyst_unosat AOIs only (complete analysed extent). Do not
   generalise "other" accuracy from buffered AOIs (3 km around mapped flood) to the whole region.
5. Pre-image quality: metrics on pixels with n_pre_dry >= 1 vs n_pre_dry == 0, plus the sensitivity run with
   label.ignore_no_dry_pre = true.
6. Urban vs open (ESA WorldCover class 50 vs rest).
7. JRC threshold sensitivity: 70 / 80 / 90 %. Implemented by recomputing the reference labels from the stored
   provider-polygon band (label tif band 2 / patch array P) for 70 % and 90 %; models are NOT retrained, so this
   measures how much the reported flood scores depend on the permanent-water definition.
8. Learning curve over number of training AOIs (2/4/6) with the storms and windows behind each level.
9. QA table from scripts/02b_make_labels.py: pre_water_in_flood, n_pre_dry statistics, range_ok, per AOI.
10. Split audit (scripts/03_split_audit.py) included as a table: storms, months, providers, label tiers, passes.
