"""Audit the train/val/test splits for domain shift and spatial leakage.

Domain shift (from configs/events.csv, AOIs with status ready or candidate):
  storms, AOIs, years, flood months, label providers, label-quality tiers, label sensors,
  S1 pass directions, share of approximate onset dates - per split.
Spatial leakage:
  minimum distance between AOI centres of different splits (also enforced by validate_events);
  if outputs/phase2_windows.geojson exists, minimum distance between exported windows of
  different splits and per-split flood prevalence of the windows.

Usage:  python scripts/03_split_audit.py [--include-candidates]
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402
from src.utils.config import _haversine_km, validate_events  # noqa: E402


def join(s):
    return ", ".join(sorted({str(v) for v in s if str(v)}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-candidates", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    ev = pd.read_csv(ROOT / cfg["paths"]["events_csv"], dtype=str).fillna("")
    keep = {"ready", "candidate"} if args.include_candidates else {"ready"}
    ev = ev[ev.status.isin(keep) & ev.proposed_split.isin(["train", "val", "test"])].copy()
    ev["month"] = ev.post_date.str[5:7]
    ev["onset_approx"] = ev.onset_status.str.startswith("approx")

    print("=== Domain profile per split ===")
    prof = ev.groupby("proposed_split").agg(
        storms=("storm_group", join), n_storms=("storm_group", "nunique"), n_aoi=("aoi_id", "count"),
        years=("year", join), months=("month", join), providers=("label_source", join),
        quality=("label_quality", join), sensors=("label_sensor", join), passes=("post_pass", join),
        onset_approx_share=("onset_approx", "mean")).reindex(["train", "val", "test"])
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        print(prof.T.to_string())

    print("\n=== AOI-centre distance between splits (km) ===")
    pts = ev.astype({"approx_lon": float, "approx_lat": float})
    for s1, s2 in combinations(["train", "val", "test"], 2):
        a, b = pts[pts.proposed_split == s1], pts[pts.proposed_split == s2]
        if len(a) and len(b):
            d = min((_haversine_km(x.approx_lon, x.approx_lat, y.approx_lon, y.approx_lat), x.aoi_id, y.aoi_id)
                    for x in a.itertuples() for y in b.itertuples())
            print(f"{s1:5s} vs {s2:5s}: min {d[0]:6.0f} km ({d[1]} ~ {d[2]})")
    problems = validate_events(pd.read_csv(ROOT / cfg["paths"]["events_csv"], dtype=str).fillna(""),
                               cfg["split"]["min_distance_km_between_splits"])
    print("validate_events:", "OK" if not problems else problems)

    wpath = ROOT / cfg["paths"]["outputs"] / "phase2_windows.geojson"
    if wpath.exists():
        import geopandas as gpd
        w = gpd.read_file(wpath)
        print("\n=== Exported windows ===")
        print(w.groupby("split").agg(n_windows=("name", "count"), n_aoi=("aoi_id", "nunique"),
                                     mean_flood_frac=("flood_frac", "mean")).round(3).to_string())
        wu = w.to_crs(3857)   # metres, adequate for a minimum-gap check at these latitudes
        for s1, s2 in combinations(["train", "val", "test"], 2):
            a, b = wu[wu.split == s1], wu[wu.split == s2]
            if len(a) and len(b):
                d = min(ga.distance(gb) for ga in a.geometry for gb in b.geometry) / 1000
                print(f"window gap {s1:5s} vs {s2:5s}: {d:6.1f} km {'<-- CHECK' if d < 2 else ''}")
    else:
        print("\n(no outputs/phase2_windows.geojson yet: run gee/02_export_windows.py --dry-run for the window check)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
