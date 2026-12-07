"""Phase 0/1: check Sentinel-1 availability for every AOI in the event catalog.

For each AOI with a single post_date it lists the S1 IW scenes within
+/- post_max_day_offset days of that date, and for each one counts the
pre-event scenes on the SAME relative orbit and pass direction inside
pre_window_days. Output: outputs/s1_availability.csv

Note: the pre window is counted back from post_date here. In Phase 2 it is
counted back from the flood onset date, which you fill in once known.

Usage (Colab or local, after `earthengine authenticate`):
    python gee/00_check_s1_availability.py --project YOUR-GEE-PROJECT-ID
    python gee/00_check_s1_availability.py --project ID --aoi TH_2019_UBON
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config, load_events  # noqa: E402


def s1_collection(ee, cfg, geom, start: str, end: str):
    s1 = cfg["sentinel1"]
    col = (ee.ImageCollection(s1["collection"])
           .filterBounds(geom)
           .filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", s1["instrument_mode"])))
    for pol in s1["polarizations"]:
        col = col.filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
    return col


def scene_table(ee, col) -> list[dict]:
    props = ["system:time_start", "platform_number", "orbitProperties_pass", "relativeOrbitNumber_start"]
    info = col.reduceColumns(ee.Reducer.toList(len(props)), props).get("list").getInfo()
    rows = []
    for t, plat, pss, rel in info:
        rows.append({"date": pd.to_datetime(t, unit="ms").strftime("%Y-%m-%d"),
                     "platform": f"S1{plat}", "pass": pss, "rel_orbit": int(rel)})
    return rows


def check_aoi(ee, cfg, row) -> list[dict]:
    s1 = cfg["sentinel1"]
    geom = ee.Geometry.Point(float(row.approx_lon), float(row.approx_lat)).buffer(5000)
    post = date.fromisoformat(row.post_date)
    off = s1["post_max_day_offset"]
    post_scenes = scene_table(ee, s1_collection(
        ee, cfg, geom, str(post - timedelta(days=off)), str(post + timedelta(days=off + 1))))

    out = []
    lo, hi = s1["pre_window_days"]
    for sc in post_scenes:
        pre_col = (s1_collection(ee, cfg, geom, str(post - timedelta(days=hi)), str(post - timedelta(days=lo) + timedelta(days=1)))
                   .filter(ee.Filter.eq("orbitProperties_pass", sc["pass"]))
                   .filter(ee.Filter.eq("relativeOrbitNumber_start", sc["rel_orbit"])))
        pre = scene_table(ee, pre_col)
        out.append({
            "aoi_id": row.aoi_id, "label_date": row.post_date,
            "post_scene_date": sc["date"], "platform": sc["platform"],
            "pass": sc["pass"], "rel_orbit": sc["rel_orbit"],
            "n_pre_same_orbit": len(pre),
            "pre_dates": ";".join(sorted({p["date"] for p in pre})),
            "pre_ok": len(pre) >= s1["pre_min_images"],
        })
    if not out:
        out.append({"aoi_id": row.aoi_id, "label_date": row.post_date, "post_scene_date": None,
                    "platform": None, "pass": None, "rel_orbit": None,
                    "n_pre_same_orbit": 0, "pre_dates": "", "pre_ok": False})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="GEE Cloud project ID")
    ap.add_argument("--aoi", default=None, help="check one aoi_id only")
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)
    cfg = load_config()
    events = load_events()
    if args.aoi:
        events = events[events["aoi_id"] == args.aoi]

    single_date = events["post_date"].fillna("").map(lambda s: bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s)))
    skipped = events.loc[~single_date, "aoi_id"].tolist()
    if skipped:
        print(f"Skipping (no single post_date yet): {skipped}")

    rows = []
    for r in events[single_date].itertuples(index=False):
        res = check_aoi(ee, cfg, r)
        rows.extend(res)
        for x in res:
            print(f"{x['aoi_id']:22s} label={x['label_date']} post={x['post_scene_date']} "
                  f"{x['platform']} {x['pass']} orbit={x['rel_orbit']} pre={x['n_pre_same_orbit']} "
                  f"{'OK' if x['pre_ok'] else 'CHECK'}")

    out = ROOT / cfg["paths"]["outputs"] / "s1_availability.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
