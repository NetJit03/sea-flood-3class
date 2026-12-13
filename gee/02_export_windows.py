"""Phase 2: choose export windows per AOI and export the input stack from Earth Engine to Drive.

Per AOI (events.csv rows with status == ready and a label_file):
  1. read the provider flood polygons (+ analysed extent) from Drive (Phase 1 downloads);
  2. post-event S1 scene = the pinned scene (post_scene_local, post_pass, post_orbit);
  3. analysed extent = provider extent (or label bbox) ∩ S1 post footprint ∩ optional aoi_bbox;
  4. windows (size_km x size_km UTM tiles): most-flooded tiles + a few low-flood tiles;
  5. pre-event S1 = median of DRY scenes (CHIRPS 3-day rain <= threshold), same pass/orbit,
     local dates in [onset - pre_max_days, onset - 1];
  6. export one int16 GeoTIFF per window, bands in config export.bands.

Labels are NOT made in GEE: scripts/02b_make_labels.py rasterises the provider polygons onto
each exported window afterwards (same grid), which avoids uploading vectors as GEE assets.

Usage (Colab):
    python gee/02_export_windows.py --project ID --dry-run           # windows + volume only
    python gee/02_export_windows.py --project ID --aoi LA_2024_VIENTIANE --max-tasks 1 --start
    python gee/02_export_windows.py --project ID --start             # all AOIs

v2 (Phase 9b): export the locked TEST AOIs of configs/events_v2.csv into a separate Drive folder,
with their own manifest (outputs/phase2_v2test_*), per-AOI UTC offset (PH/MY +8, MM +6.5) and
at most --max-eval windows per AOI (default windows.max_per_aoi_test_v2):
    python gee/02_export_windows.py --project ID --events configs/events_v2.csv --split test --tag _v2test --dry-run
    python gee/02_export_windows.py --project ID --events configs/events_v2.csv --split test --tag _v2test --start
The pool reuses the 121 v1 windows already exported (no re-export).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.s1_dates import pre_window  # noqa: E402
from src.data.windows import (drop_cross_split_overlaps, drop_overlaps_within_event,  # noqa: E402
                              extent_from_rule, make_windows)
from src.utils import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("chk", ROOT / "gee" / "00_check_s1_availability.py")
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)  # reuse s1_scenes() and rain_3day()


def split_of(row) -> str:
    """v2 catalog: split_v2 (pool/test); v1 catalog: proposed_split (train/val/test)."""
    v = getattr(row, "split_v2", "")
    return v if v else row.proposed_split


def select_rows(ev: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    """Rows to export: v1 = status ready with a label file; v2 = active rows of the chosen split_v2."""
    ev = ev[ev.label_file != ""]
    if "split_v2" in ev.columns and split:
        return ev[(ev.status != "excluded") & (ev.split_v2 == split)]
    return ev[ev.status == "ready"]


def read_label(path: Path, flt: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(path)
    if flt and flt != "all":
        col, val = [s.strip() for s in flt.split("==")]
        g = g[g[col].astype(str) == val]
    return g


def s1_base(ee, cfg, region, pss: str, orbit: int):
    s1 = cfg["sentinel1"]
    col = (ee.ImageCollection(s1["collection"]).filterBounds(region)
           .filter(ee.Filter.eq("instrumentMode", s1["instrument_mode"]))
           .filter(ee.Filter.eq("orbitProperties_pass", pss))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", int(orbit))))
    for pol in s1["polarizations"]:
        col = col.filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
    return col


def local_day_filter(ee, days: list[date], tz: float):
    """ee.Filter matching scenes whose LOCAL date is one of `days`."""
    fs = []
    for d in days:
        start = datetime(d.year, d.month, d.day) - timedelta(hours=tz)
        fs.append(ee.Filter.date(start.strftime("%Y-%m-%dT%H:%M:%S"),
                                 (start + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S")))
    return ee.Filter.Or(*fs) if len(fs) > 1 else fs[0]


def post_collection(ee, cfg, region, row):
    """The pinned post-event scene (all GRD slices of that pass), +/- 30 min around its time."""
    t_utc = (datetime.strptime(row.post_scene_local, "%Y-%m-%d %H:%M")
             - timedelta(hours=chk.row_tz(row, cfg)))
    base = s1_base(ee, cfg, region, row.post_pass, int(float(row.post_orbit)))
    return base.filterDate((t_utc - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S"),
                           (t_utc + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S"))


def build_stack(ee, cfg, region, row, pre_days: list[date]):
    """Input stack for one window (int16). Pre-event image = per-PIXEL median of dry scenes:
    each pre scene is masked where CHIRPS 3-day rain (local date d-2..d) > threshold, so local
    storms only remove the affected pixels; pixels with no dry scene fall back to the median of
    all pre scenes. Band n_pre_dry records how many dry scenes each pixel used (QA/statistics)."""
    s1, anc, ex = cfg["sentinel1"], cfg["ancillary"], cfg["export"]
    tz, k, nod, cl = chk.row_tz(row, cfg), ex["db_scale_factor"], ex["nodata"], ex["clamp"]
    post_col = post_collection(ee, cfg, region, row)
    pre_col = s1_base(ee, cfg, region, row.post_pass, int(float(row.post_orbit))).filter(
        local_day_filter(ee, pre_days, tz)).select(["VV", "VH"])

    chirps = ee.ImageCollection(anc["chirps"]["id"]).select(anc["chirps"]["band"])
    thr = s1["pre_max_rain_3day_mm"]

    def dry_mask(img):
        t = ee.Date(img.get("system:time_start")).advance(tz, "hour")
        day = ee.Date.fromYMD(t.get("year"), t.get("month"), t.get("day"))
        rain = chirps.filterDate(day.advance(-2, "day"), day.advance(1, "day")).sum()
        return img.updateMask(rain.lte(thr))

    pre_dry = pre_col.map(dry_mask)
    db_lo, db_hi = cl["s1_db"]
    post = post_col.select(["VV", "VH"]).mosaic().clamp(db_lo, db_hi).multiply(k).rename(["post_VV", "post_VH"])
    pre = (pre_dry.median().unmask(pre_col.median()).clamp(db_lo, db_hi)
           .multiply(k).rename(["pre_VV", "pre_VH"]))
    n_dry = pre_dry.select("VV").count().unmask(0).rename("n_pre_dry")

    demc = ee.ImageCollection(anc["dem"]["id"]).select(anc["dem"]["band"])
    dem = demc.mosaic().setDefaultProjection(demc.first().projection())
    slope = ee.Terrain.slope(dem).multiply(ex["slope_scale"])
    hand = ee.Image(anc["hand"]["id"]).select(anc["hand"]["band"]).clamp(*cl["hand_m"]).multiply(ex["hand_scale"])
    jrc = ee.Image(anc["jrc"]["id"]).select(anc["jrc"]["band"])
    wc = ee.ImageCollection(anc["worldcover"]["id"]).first().select(anc["worldcover"]["band"])

    img = ee.Image.cat([
        ee.Image.cat([post, pre]).unmask(nod),
        dem.clamp(*cl["dem_m"]).unmask(0).rename("dem"), hand.unmask(0).rename("hand"),
        slope.unmask(0).rename("slope"), jrc.unmask(0).rename("jrc_occurrence"),
        wc.unmask(0).rename("worldcover"), n_dry,
    ]).round().toInt16()
    return img.select(ex["bands"]), post_col


def merge_outputs(out: Path, tag: str, aois: list[str], new, kind: str):
    """--append: keep the other AOIs already in phase2{tag}_{kind}; replace only `aois`."""
    old_p = out / f"phase2{tag}_{kind}"
    if not old_p.exists():
        return new
    old = gpd.read_file(old_p) if kind.endswith("geojson") else pd.read_csv(old_p, dtype={"task_id": str})
    old = old[~old.aoi_id.isin(aois)]
    clash = set(old["name"]) & set(new["name"]) if "name" in old and "name" in new else set()
    if clash:
        raise SystemExit(f"window names already in {old_p.name}: {sorted(clash)[:5]}")
    print(f"--append: kept {len(old)} rows of other AOIs in {old_p.name}")
    return pd.concat([old, new], ignore_index=True)


def plan_aoi(ee, cfg, row, labels_root: Path, wcfg: dict, pre_max_default: int, max_eval: int | None = None):
    s1 = cfg["sentinel1"]
    label = read_label(labels_root / row.label_file, row.label_filter)
    ext_gdf = gpd.read_file(labels_root / row.extent_file) if row.extent_file else None
    bb = (ext_gdf if ext_gdf is not None else label).to_crs(4326).total_bounds
    region = ee.Geometry.Rectangle([float(v) for v in bb])

    post_col = post_collection(ee, cfg, region, row)
    fp = ee.FeatureCollection(post_col.map(lambda i: ee.Feature(i.geometry()))).union(100).first().geometry()
    footprint = shape(fp.getInfo())
    extent = extent_from_rule(row.extent_rule, ext_gdf, label, footprint, getattr(row, "aoi_bbox", "") or "",
                              near_flood_buffer_m=cfg["label"]["near_flood_buffer_km"] * 1000)
    if extent.is_empty:
        raise RuntimeError(f"{row.aoi_id}: empty extent (check label/extent files and S1 footprint)")

    split = split_of(row)
    is_eval = split in ("val", "test")
    n_eval = max_eval or wcfg["max_per_aoi_eval"]
    wins = make_windows(label, extent, wcfg["size_km"] * 1000, wcfg["min_flood_frac"],
                        n_eval if is_eval else wcfg["max_per_aoi"], wcfg["n_low_per_aoi"],
                        seed=wcfg["seed"], res=cfg["export"]["scale_m"],
                        mode="proportional" if is_eval else "top")

    onset = date.fromisoformat(row.onset_date) if row.onset_date else None
    pre_max = int(float(row.pre_max_days)) if row.pre_max_days else pre_max_default
    w_lo, w_hi = pre_window(date.fromisoformat(row.post_date), onset, tuple(s1["pre_window_days"]), pre_max)
    ext_region = ee.Geometry(mapping(extent.envelope))
    cand = [s for s in chk.s1_scenes(ee, cfg, ext_region, w_lo, w_hi, chk.row_tz(row, cfg))
            if s["pass"] == row.post_pass and s["rel_orbit"] == int(float(row.post_orbit))]
    pre_days = sorted({s["local"].date() for s in cand})
    if not pre_days:
        raise RuntimeError(f"{row.aoi_id}: no pre-event scenes in {w_lo}..{w_hi}")
    rain = chk.rain_3day(ee, cfg, ext_region, pre_days)          # AOI mean, for the log only
    pre_flag = f"{len(pre_days)} pre ({sum(1 for d in pre_days if (rain.get(str(d)) or 0) <= s1['pre_max_rain_3day_mm'])} dry at AOI mean); pixel-wise dry mask"

    wins = wins.assign(aoi_id=row.aoi_id, event_id=row.event_id, storm_group=row.storm_group,
                       split=split, label_quality=row.label_quality,
                       pre_window=f"{w_lo}..{w_hi}", pre_days=";".join(map(str, pre_days)), pre_flag=pre_flag,
                       post_scene_local=row.post_scene_local)
    return wins, extent, pre_days


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--aoi", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true", help="plan windows only, no export")
    ap.add_argument("--append", action="store_true",
                    help="with --aoi: add these AOIs to the existing phase2{tag}_* outputs instead of replacing them")
    ap.add_argument("--start", action="store_true", help="start the GEE export tasks")
    ap.add_argument("--max-tasks", type=int, default=None, help="start at most N tasks (testing)")
    ap.add_argument("--events", default=None, help="catalog CSV (default: config paths.events_csv)")
    ap.add_argument("--split", default=None, help="v2 catalog: export rows whose split_v2 is this (test/pool)")
    ap.add_argument("--tag", default="", help="suffix for outputs/phase2<tag>_* and the Drive export folder")
    ap.add_argument("--max-eval", type=int, default=None, help="windows per eval AOI (default: config)")
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)
    cfg = load_config()
    wcfg = cfg["windows"]
    labels_root = Path(cfg["project"]["drive_root"]) / "data" / "labels_vector"
    ev = pd.read_csv(ROOT / (args.events or cfg["paths"]["events_csv"]), dtype=str).fillna("")
    ev = select_rows(ev, args.split)
    max_eval = args.max_eval or (wcfg.get("max_per_aoi_test_v2") if args.split == "test" else None)
    export_folder = cfg["project"]["gee_export_folder"] + args.tag
    if args.aoi:
        ev = ev[ev.aoi_id.isin(args.aoi)]

    plans, extents, pre_by_aoi = [], [], {}
    for row in ev.itertuples(index=False):
        wins, extent, pre_days = plan_aoi(ee, cfg, row, labels_root, wcfg, cfg["sentinel1"]["pre_max_days_before_onset"],
                                          max_eval)
        plans.append(wins.to_crs(4326))
        extents.append({"aoi_id": row.aoi_id, "geometry": extent})
        pre_by_aoi[row.aoi_id] = pre_days
        print(f"{row.aoi_id:22s} split={split_of(row):5s} windows={len(wins):2d} "
              f"kinds={wins.kind.value_counts().to_dict()} flood% sel={wins.flood_frac.mean():.1%} "
              f"aoi={wins.aoi_mean_flood_frac.iloc[0] if len(wins) else 0:.1%} | {wins.pre_flag.iloc[0] if len(wins) else ''}")

    allw = gpd.GeoDataFrame(pd.concat(plans, ignore_index=True), crs=4326)
    before = len(allw)
    allw = drop_overlaps_within_event(allw, group_col="storm_group")
    n1 = len(allw)
    allw = drop_cross_split_overlaps(allw, min_gap_m=wcfg["min_gap_km_between_splits"] * 1000).reset_index(drop=True)
    allw["name"] = allw.aoi_id + "_" + allw.win_id
    print(f"\nwindows: {len(allw)} (dropped {before - n1} overlapping within a storm group, "
          f"{n1 - len(allw)} train/val windows too close to a more protected split)")
    print(allw.groupby("split").agg(n_windows=("name", "count"), n_aoi=("aoi_id", "nunique")).to_string())
    px = (wcfg["size_km"] * 1000 / cfg["export"]["scale_m"]) ** 2
    gb = len(allw) * px * len(cfg["export"]["bands"]) * 2 / 1e9
    print(f"upper bound of Drive volume (uncompressed int16): {gb:.1f} GB")

    out = ROOT / cfg["paths"]["outputs"]
    out.mkdir(parents=True, exist_ok=True)
    T = args.tag
    if args.append and not args.aoi:
        raise SystemExit("--append needs --aoi")

    def merged(new, kind):
        return merge_outputs(out, T, args.aoi, new, kind) if args.append else new

    merged(allw, "windows.geojson").to_file(out / f"phase2{T}_windows.geojson", driver="GeoJSON")
    merged(gpd.GeoDataFrame(extents, crs=4326), "aoi_extents.geojson").to_file(out / f"phase2{T}_aoi_extents.geojson", driver="GeoJSON")

    if args.dry_run or not args.start:
        merged(allw.drop(columns="geometry"), "manifest.csv").to_csv(out / f"phase2{T}_manifest.csv", index=False)
        print(f"Dry run: nothing exported. Saved outputs/phase2{T}_windows.geojson, phase2{T}_aoi_extents.geojson, phase2{T}_manifest.csv")
        return 0

    ex = cfg["export"]
    task_ids = []
    ev_idx = ev.set_index("aoi_id")
    for i, w in allw.iterrows():
        if args.max_tasks is not None and i >= args.max_tasks:
            task_ids.append("")
            continue
        row = ev_idx.loc[w.aoi_id]
        proj = f"EPSG:{int(w.epsg)}"
        region = ee.Geometry.Rectangle([w.xmin, w.ymin, w.xmax, w.ymax], proj, False)
        img, _ = build_stack(ee, cfg, region, row, pre_by_aoi[w.aoi_id])
        task = ee.batch.Export.image.toDrive(
            image=img, description=w["name"][:100], folder=export_folder,
            fileNamePrefix=w["name"], region=region, crs=proj,
            crsTransform=[ex["scale_m"], 0, w.xmin, 0, -ex["scale_m"], w.ymax], maxPixels=1e9)
        task.start()
        task_ids.append(task.id)
        print(f"started {w['name']} -> {task.id}")
    allw["task_id"] = task_ids
    merged(allw.drop(columns="geometry"), "manifest.csv").to_csv(out / f"phase2{T}_manifest.csv", index=False)
    print(f"Drive folder: {export_folder}")
    print(f"Started {sum(bool(t) for t in task_ids)} tasks. Monitor: https://code.earthengine.google.com/tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
