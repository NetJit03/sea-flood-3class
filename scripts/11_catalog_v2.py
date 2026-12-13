"""Phase 9a: check the v2 event catalog (configs/events_v2.csv) before anything is exported.

v2 design (DESIGN_DECISIONS rows 28-30):
  * POOL = every v1 AOI (old train + val + test) + new pool AOIs -> grouped 10-fold CV
  * TEST = new, news-confirmed ASEAN events from storms that are NOT in the pool,
    every test AOI >= 50 km from every pool AOI centre and pool window
  * CV GROUP = landscape cluster (AOIs < 50 km apart, e.g. Vientiane 2024 + 2025), not the
    bare AOI, so the same place in two years never sits in both a training and a validation fold

What it prints / writes (no Earth Engine needed):
  * validator problems (exit code 1 if any)
  * test list with priority, label provider/sensor and what is still to verify
  * pool CV groups -> outputs/catalog_v2_groups.csv
    (uses outputs/phase2_windows.geojson window centres when present, else AOI centres)

Usage:
    python scripts/11_catalog_v2.py
    python scripts/11_catalog_v2.py --events configs/events_v2.csv --folds 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config, load_events_v2, site_clusters, validate_events_v2  # noqa: E402


def pool_windows(outputs: Path) -> pd.DataFrame | None:
    """Window centres (aoi_id, lon, lat) of the exported v1 windows, if the geojson is there."""
    p = outputs / "phase2_windows.geojson"
    if not p.exists():
        return None
    import geopandas as gpd
    w = gpd.read_file(p).to_crs(4326)
    c = w.geometry.to_crs(3857).centroid.to_crs(4326)
    return pd.DataFrame({"aoi_id": w["aoi_id"].values, "lon": c.x.values, "lat": c.y.values})


def groups_table(ev: pd.DataFrame, windows: pd.DataFrame | None, km: float) -> pd.DataFrame:
    act = ev[(ev.status != "excluded") & (ev.split_v2 == "pool")].copy()
    cl = site_clusters(act, km=km, windows=windows)
    act["cv_group"] = act["aoi_id"].map(cl)
    act["has_label"] = act["status"].isin(["ready", "exported", "qa_passed"])
    if windows is not None:
        n = windows.groupby("aoi_id").size()
        act["n_windows_v1"] = act["aoi_id"].map(n).fillna(0).astype(int)
    return act[["cv_group", "aoi_id", "storm_group", "country", "status", "has_label"]
               + (["n_windows_v1"] if windows is not None else [])].sort_values(["cv_group", "aoi_id"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="configs/events_v2.csv")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--km", type=float, default=50.0)
    args = ap.parse_args(argv)

    cfg = load_config()
    out = ROOT / cfg["paths"]["outputs"]
    ev = load_events_v2(args.events).fillna("")
    win = pool_windows(out)
    print("pool windows from outputs/phase2_windows.geojson:", "yes" if win is not None else "no (AOI centres used)")

    probs = validate_events_v2(ev, min_km=args.km, pool_windows=win)
    print("\nVALIDATOR:", "OK" if not probs else "")
    for p in probs:
        print("  PROBLEM:", p)

    test = ev[(ev.split_v2 == "test") & (ev.status != "excluded")]
    print(f"\nTEST: {len(test)} AOIs, {test.storm_group.nunique()} storm groups, "
          f"countries {sorted(test.country.unique())}")
    cols = ["priority", "aoi_id", "post_date", "label_source", "label_sensor", "verify_todo"]
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        print(test.sort_values(["priority", "aoi_id"])[cols].to_string(index=False))

    g = groups_table(ev, win, args.km)
    n_groups = g.cv_group.nunique()
    n_lab = g[g.has_label].cv_group.nunique()
    print(f"\nPOOL: {len(g)} AOIs in {n_groups} CV groups ({n_lab} groups already have labels)")
    multi = g.groupby("cv_group").filter(lambda x: len(x) > 1)
    if len(multi):
        print("groups with more than one AOI (kept together in one fold):")
        print(multi.to_string(index=False))
    if n_lab < args.folds:
        print(f"WARNING: {n_lab} labelled groups < {args.folds} folds -> add pool AOIs or lower --folds "
              f"(a fold must hold at least one group)")
    storms = g.groupby("storm_group").cv_group.nunique()
    shared = storms[storms > 1]
    if len(shared):
        print("note: these storms span several CV groups, so a validation fold may share a storm with "
              "training folds (accepted: grouping by AOI/landscape, not storm):", shared.to_dict())

    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "catalog_v2_groups.csv", index=False)
    print("\nSaved", out / "catalog_v2_groups.csv")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())
