"""Phase 1: match Sentinel-1 scenes to each AOI's label and list usable pre-event images.

v2 (after the first run on 2026-12-07):
  * compares dates in LOCAL time (UTC+7): descending passes (~06:00 local) are stored by
    GEE on the previous UTC day, so "label 18 Sep vs scene 17 Sep" is usually the same scene;
  * removes duplicate GRD slices of one pass (they were double-counted);
  * pre window counted back from the flood ONSET (events.csv: onset_date), so images taken
    after the flood started are not used as "pre";
  * CHIRPS 3-day rainfall per pre image; wet days (wet soil, ponding) are flagged.

Output: outputs/s1_availability_v2.csv

v3 (Phase 9a, v2 catalog):
  * --events configs/events_v2.csv --split test|pool : check the new catalog;
  * per-AOI UTC offset (column utc_offset_h: PH/MY 8, MM 6.5), config value otherwise;
  * post_date given as a RANGE "YYYY-MM-DD/YYYY-MM-DD" -> list every S1 acquisition in the
    range (flag RANGE_LIST) so the label product's scene can be pinned;
  * platform column shows S1A / S1C / S1D (GISTDA 2026 maps use Sentinel-1D: if no S1D
    scene appears on that date, GEE has not ingested it -> flag NO_S1_WITHIN_1_DAY_LOCAL).

Usage:
    python gee/00_check_s1_availability.py --project YOUR-GEE-PROJECT-ID
    python gee/00_check_s1_availability.py --project ID --aoi MM_2024_YAGI --pre-max-days 96
    python gee/00_check_s1_availability.py --project ID --events configs/events_v2.csv --split test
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
RANGE = re.compile(r"(\d{4}-\d{2}-\d{2})/(\d{4}-\d{2}-\d{2})")


def row_tz(row, cfg) -> float:
    """UTC offset of the AOI (events_v2 column utc_offset_h), else the config default."""
    v = getattr(row, "utc_offset_h", None)
    try:
        return float(v) if v not in (None, "") and str(v) != "nan" else float(cfg["sentinel1"]["local_utc_offset_hours"])
    except (TypeError, ValueError):
        return float(cfg["sentinel1"]["local_utc_offset_hours"])


def s1_scenes(ee, cfg, geom, start: date, end_incl: date, tz: float | None = None) -> list[dict]:
    """Deduplicated S1 IW VV+VH acquisitions whose LOCAL date is in [start, end_incl]."""
    s1 = cfg["sentinel1"]
    tz = s1["local_utc_offset_hours"] if tz is None else tz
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


def list_range(ee, cfg, row) -> list[dict]:
    """post_date is a range: list every acquisition so the provider's scene can be pinned."""
    geom = ee.Geometry.Point(float(row.approx_lon), float(row.approx_lat)).buffer(5000)
    a, b = RANGE.fullmatch(row.post_date).groups()
    tz = row_tz(row, cfg)
    scenes = s1_scenes(ee, cfg, geom, date.fromisoformat(a), date.fromisoformat(b), tz)
    out = [{"aoi_id": row.aoi_id, "label_date": row.post_date, "post_utc": x["utc"].strftime("%Y-%m-%d %H:%M"),
            "post_local": x["local"].strftime("%Y-%m-%d %H:%M"), "platform": x["platform"], "pass": x["pass"],
            "rel_orbit": x["rel_orbit"], "flag": "RANGE_LIST"} for x in scenes]
    return out or [{"aoi_id": row.aoi_id, "label_date": row.post_date, "flag": "NO_S1_IN_RANGE"}]


def check_aoi(ee, cfg, row, pre_max_days: int) -> list[dict]:
    s1 = cfg["sentinel1"]
    tz = row_tz(row, cfg)
    geom = ee.Geometry.Point(float(row.approx_lon), float(row.approx_lat)).buffer(5000)
    label = date.fromisoformat(row.post_date)
    onset = date.fromisoformat(row.onset_date) if isinstance(row.onset_date, str) and ISO.fullmatch(row.onset_date) else None
    off = s1["post_max_day_offset"]

    posts = s1_scenes(ee, cfg, geom, label - timedelta(days=off), label + timedelta(days=off), tz)
    w_lo, w_hi = pre_window(label, onset, tuple(s1["pre_window_days"]), pre_max_days)

    out = []
    for p in posts:
        pre = [s for s in s1_scenes(ee, cfg, geom, w_lo, w_hi, tz)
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
    ap.add_argument("--events", default=None, help="catalog CSV (default configs/events.csv)")
    ap.add_argument("--split", default=None, help="with a v2 catalog: only rows whose split_v2 is this (test/pool)")
    ap.add_argument("--out", default=None, help="output CSV name in outputs/ (default s1_availability_v2.csv)")
    ap.add_argument("--pre-max-days", type=int, default=None,
                    help="override sentinel1.pre_max_days_before_onset (e.g. 96 where orbits are sparse)")
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)
    cfg = load_config()
    pre_max = args.pre_max_days or cfg["sentinel1"]["pre_max_days_before_onset"]
    ev = load_events(args.events) if args.events else load_events()
    if args.split:
        ev = ev[ev["split_v2"] == args.split]
    if args.aoi:
        ev = ev[ev["aoi_id"] == args.aoi]
    pdates = ev["post_date"].fillna("")
    active = ev["status"] != "excluded"
    if "split_v2" in ev.columns:
        active &= ev["split_v2"] != "exclude"
    single = pdates.map(lambda s: bool(ISO.fullmatch(s))) & active
    ranged = pdates.map(lambda s: bool(RANGE.fullmatch(s))) & active
    print("Skipping (no post_date or excluded):", ev.loc[~(single | ranged), "aoi_id"].tolist())

    rows = []
    for r in ev[ranged].itertuples(index=False):
        for x in list_range(ee, cfg, r):
            rows.append(x)
            print(f"{x['aoi_id']:22s} range={r.post_date} post_local={x.get('post_local')} {x.get('platform', '')} "
                  f"{x.get('pass', '')} orbit={x.get('rel_orbit', '')} -> {x['flag']}")
    for r in ev[single].itertuples(index=False):
        for x in check_aoi(ee, cfg, r, pre_max):
            rows.append(x)
            print(f"{x['aoi_id']:22s} label={x['label_date']} post_local={x.get('post_local')} {x.get('platform', '')} "
                  f"{x.get('pass', '')} orbit={x.get('rel_orbit', '')} pre={x.get('n_pre', 0)} "
                  f"dry={x.get('n_pre_dry', 0)} -> {x['flag']}")

    out = ROOT / cfg["paths"]["outputs"] / (args.out or "s1_availability_v2.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
