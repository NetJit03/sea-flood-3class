"""Phase 2b: after the GEE exports finish, build the 3-class label raster for every window.

Reads outputs/phase2_manifest.csv and phase2_aoi_extents.geojson (written by
gee/02_export_windows.py), each exported stack <name>.tif in the Drive export folder and the
provider flood polygons, and writes <name>_label.tif next to the stack
(0 other, 1 permanent water, 2 flood, 255 ignore). Also writes per-window class counts to
outputs/phase2_label_stats.csv (descriptive statistics for the report).

Usage (Colab, after all tasks show COMPLETED):
    python scripts/02b_make_labels.py
    python scripts/02b_make_labels.py --events configs/events_v2.csv --tag _v2test   # v2 test windows
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.labels import build_label, class_counts, qa_stats, quicklook  # noqa: E402
from src.utils import load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=None)
    ap.add_argument("--tag", default="", help="same tag as gee/02_export_windows.py (manifest + Drive folder)")
    args = ap.parse_args(argv)
    cfg = load_config()
    out = ROOT / cfg["paths"]["outputs"]
    T = args.tag
    man = pd.read_csv(out / f"phase2{T}_manifest.csv", dtype=str).fillna("")
    ext = gpd.read_file(out / f"phase2{T}_aoi_extents.geojson").set_index("aoi_id")
    ev = pd.read_csv(ROOT / (args.events or cfg["paths"]["events_csv"]), dtype=str).fillna("").set_index("aoi_id")
    drive = Path(cfg["project"]["drive_root"]).parent          # .../MyDrive
    stacks = drive / (cfg["project"]["gee_export_folder"] + T)
    labels_root = Path(cfg["project"]["drive_root"]) / "data" / "labels_vector"
    thr = cfg["label"]["permanent_water"]["threshold_pct"]

    cache, rows, missing = {}, [], []
    for w in man.itertuples(index=False):
        tif = stacks / f"{w.name}.tif"
        if not tif.exists():
            missing.append(w.name)
            continue
        if w.aoi_id not in cache:
            e = ev.loc[w.aoi_id]
            g = gpd.read_file(labels_root / e.label_file)
            if e.label_filter and e.label_filter != "all":
                col, val = [s.strip() for s in e.label_filter.split("==")]
                g = g[g[col].astype(str) == val]
            cache[w.aoi_id] = g
        y, prof, poly = build_label(str(tif), cache[w.aoi_id], ext.loc[w.aoi_id].geometry,
                                    cfg["export"]["bands"], thr, cfg["export"]["nodata"],
                                    ignore_no_dry_pre=cfg["label"]["ignore_no_dry_pre"], return_polygon=True)
        with rasterio.open(stacks / f"{w.name}_label.tif", "w", **prof) as dst:
            dst.write(y, 1)          # band 1: 3-class label used for training
            dst.write(poly, 2)       # band 2: raw provider flood polygon (JRC-threshold sensitivity)
        c = class_counts(y)
        with rasterio.open(tif) as src:
            arr = src.read()
        q = qa_stats(arr, y, cfg["export"]["bands"], cfg["export"]["nodata"],
                     cfg["label"]["pre_water_db"], cfg["export"]["db_scale_factor"])
        ql_dir = Path(cfg["project"]["drive_root"]) / "outputs" / f"quicklooks{T}"
        ql_dir.mkdir(parents=True, exist_ok=True)
        quicklook(arr, y, cfg["export"]["bands"], cfg["export"]["nodata"],
                  f"{w.name} | {w.split} | {w.label_quality}", str(ql_dir / f"{w.name}.png"))
        rows.append({"name": w.name, "aoi_id": w.aoi_id, "storm_group": w.storm_group, "split": w.split,
                     "label_quality": w.label_quality, "kind": w.kind, **c, **q})
        valid = max(c["other"] + c["permanent"] + c["flood"], 1)
        print(f"{w.name:28s} flood={c['flood'] / valid:6.1%} perm={c['permanent'] / valid:6.1%} "
              f"ignore={c['ignore'] / y.size:6.1%} preWater|flood={q['pre_water_in_flood']:.1%} "
              f"nDry={q['n_pre_dry_mean']:.1f} range_ok={q['range_ok']}")

    stats = pd.DataFrame(rows)
    stats.to_csv(out / f"phase2{T}_label_stats.csv", index=False)
    if len(stats):
        print("\nPixels per split and class:")
        print(stats.groupby("split")[["other", "permanent", "flood", "ignore"]].sum().to_string())
        print("\nQA per AOI (flag: pre_water_in_flood > 0.2, n_pre_dry_zero_frac > 0.5, range_ok False):")
        print(stats.groupby("aoi_id")[["pre_water_in_flood", "n_pre_dry_mean", "n_pre_dry_zero_frac",
                                       "n_pre_dry_zero_in_flood", "n_pre_dry_zero_in_other", "range_ok"]]
              .agg({"pre_water_in_flood": "mean", "n_pre_dry_mean": "mean", "n_pre_dry_zero_frac": "mean",
                    "n_pre_dry_zero_in_flood": "mean", "n_pre_dry_zero_in_other": "mean", "range_ok": "all"})
              .round(3).to_string())
    print(f"Quicklooks: {Path(cfg['project']['drive_root']) / 'outputs' / f'quicklooks{T}'}")
    if missing:
        print(f"\n{len(missing)} stacks not found yet (export still running?): {missing[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
