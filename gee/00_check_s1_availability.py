"""Phase 1: match Sentinel-1 scenes to each AOI's label and list usable pre-event images.

v2 (after the first run on 2026-12-07):
  * compares dates in LOCAL time (UTC+7): descending passes (~06:00 local) are stored by
    GEE on the previous UTC day, so "label 18 Sep vs scene 17 Sep" is usually the same scene;
  * removes duplicate GRD slices of one pass (they were double-counted);
  * pre window counted back from the flood ONSET (events.csv: onset_date), so images taken
    after the flood started are not used as "pre";
  * CHIRPS 3-day rainfall per pre image; wet days (wet soil, ponding) are flagged.

Output: outputs/s1_availability_v2.csv

Usage:
    python gee/00_check_s1_availability.py --project YOUR-GEE-PROJECT-ID
    python gee/00_check_s1_availability.py --project ID --aoi MM_2024_YAGI --pre-max-days 96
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
from src.data.s1_dates import dedupe_scenes, match_offset, pre_window, utc_and_local  # noqa: E402
from src.utils import load_config, load_events  # noqa: E402

ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def s1_scenes(ee, cfg, geom, start: date, end_incl: date) -> list[dict]:
    """Deduplicated S1 IW VV+VH acquisitions whose LOCAL date is in [start, end_incl]."""
    s1 = cfg["sentinel1"]
    tz = s1["local_utc_offset_hours"]
    col = (ee.ImageCollection(s1["collection"])
           .filterBounds(geom)
           .filterDate(str(start - timedelta(days=1)), str(end_incl + timedelta(days=2)))
           .filter(ee.Filter.eq("instrumentMode", s1["instrument_mode"])))
    for pol in s1["polarizations"]:
        col = col.filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
    props = ["system:time_start", "platform_number", "orbitProperties_pass", "relativeOrbitNumber_start"]
    rows = []
    for t, plat, pss, rel in col.reduceColumns(ee.Reducer.toList(len(props)), props).get("list").getInfo():
        utc, local = utc_and_local(t, tz)
        if start <= local.date() <= end_incl:
            rows.append({"utc": utc, "local": local, "platform": f"S1{plat}", "pass": pss, "rel_orbit": int(rel)})
    return dedupe_scenes(rows)


def rain_3day(ee, cfg, geom, days: list[date]) -> dict[str, float]:
    """Mean CHIRPS rainfall (mm) over the AOI buffer for day-2 .. day, one server call."""
    if not days:
        return {}
    ch = cfg["ancillary"]["chirps"]

    def feat(s):
        d = ee.Date(s)
        img = (ee.ImageCollection(ch["id"]).filterDate(d.advance(-2, "day"), d.advance(1, "day"))
               .select(ch["band"]).sum())
        v = img.reduceRegion(ee.Reducer.mean(), geom, 5566).get(ch["band"])
        return ee.Feature(None, {"date": s, "rain": v})

    fc = ee.FeatureCollection(ee.List([str(d) for d in days]).map(feat))
    pairs = fc.reduceColumns(ee.Reducer.toList(2), ["date", "rain"]).get("list").getInfo()
    return {d: (round(r, 1) if r is not None else None) for d, r in pairs}


def check_aoi(ee, cfg, row, pre_max_days: int) -> list[dict]:
    s1 = cfg["sentinel1"]
    geom = ee.Geometry.Point(float(row.approx_lon), float(row.approx_lat)).buffer(5000)
    label = date.fromisoformat(row.post_date)
    onset = date.fromisoformat(row.onset_date) if isinstance(row.onset_date, str) and ISO.fullmatch(row.onset_date) else None
    off = s1["post_max_day_offset"]

    posts = s1_scenes(ee, cfg, geom, label - timedelta(days=off), label + timedelta(days=off))
    w_lo, w_hi = pre_window(label, onset, tuple(s1["pre_window_days"]), pre_max_days)

    out = []
    for p in posts:
        pre = [s for s in s1_scenes(ee, cfg, geom, w_lo, w_hi)
               if s["pass"] == p["pass"] and s["rel_orbit"] == p["rel_orbit"]]
        pre_days = [s["local"].date() for s in pre]
        rain = rain_3day(ee, cfg, geom, pre_days)
        dry = [d for d in pre_days if rain.get(str(d)) is not None and rain[str(d)] <= s1["pre_max_rain_3day_mm"]]
        offset = match_offset(p["local"].date(), label)
        flags = []
        if offset != 0:
            flags.append(f"DATE_OFFSET_{offset:+d}")
        if len(dry) < s1["pre_min_images"]:
            flags.append("FEW_DRY_PRE")
        out.append({
            "aoi_id": row.aoi_id, "label_date": str(label), "onset_date": str(onset) if onset else "",
            "post_utc": p["utc"].strftime("%Y-%m-%d %H:%M"), "post_local": p["local"].strftime("%Y-%m-%d %H:%M"),
            "offset_days_local": offset, "platform": p["platform"], "pass": p["pass"], "rel_orbit": p["rel_orbit"],
            "pre_window_local": f"{w_lo}..{w_hi}", "n_pre": len(pre_days),
            "pre_dates_rain3d_mm": ";".join(f"{d}:{rain.get(str(d))}" for d in pre_days),
            "n_pre_dry": len(dry), "pre_dry_dates": ";".join(map(str, dry)),
            "flag": "OK" if not flags else "|".join(flags),
        })
    if not out:
        out.append({"aoi_id": row.aoi_id, "label_date": str(label), "onset_date": str(onset) if onset else "",
                    "flag": "NO_S1_WITHIN_1_DAY_LOCAL"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--aoi", default=None)
    ap.add_argument("--pre-max-days", type=int, default=None,
                    help="override sentinel1.pre_max_days_before_onset (e.g. 96 where orbits are sparse)")
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)
    cfg = load_config()
    pre_max = args.pre_max_days or cfg["sentinel1"]["pre_max_days_before_onset"]
    ev = load_events()
    if args.aoi:
        ev = ev[ev["aoi_id"] == args.aoi]
    ok = ev["post_date"].fillna("").map(lambda s: bool(ISO.fullmatch(s))) & (ev["status"] != "excluded")
    print("Skipping (no single post_date or excluded):", ev.loc[~ok, "aoi_id"].tolist())

    rows = []
    for r in ev[ok].itertuples(index=False):
        for x in check_aoi(ee, cfg, r, pre_max):
            rows.append(x)
            print(f"{x['aoi_id']:22s} label={x['label_date']} post_local={x.get('post_local')} "
                  f"{x.get('pass', '')} orbit={x.get('rel_orbit', '')} pre={x.get('n_pre', 0)} "
                  f"dry={x.get('n_pre_dry', 0)} -> {x['flag']}")

    out = ROOT / cfg["paths"]["outputs"] / "s1_availability_v2.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
