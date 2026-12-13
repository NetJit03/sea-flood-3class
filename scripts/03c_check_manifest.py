"""Check a phase2{tag} manifest against the GeoTIFF stacks on Drive (after a manifest was re-planned).

The window planner is deterministic, so a lost manifest can be rebuilt with the same dry run.
This script proves the rebuilt one matches what was exported: same window names, same bounds.

  python scripts/03c_check_manifest.py --tag _v2test
  python scripts/03c_check_manifest.py --tag _v2pool
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402


def check(manifest: Path, stacks: Path, tol_m: float = 1.0) -> pd.DataFrame:
    import rasterio
    m = pd.read_csv(manifest)
    tifs = {p.stem for p in stacks.glob("*.tif") if not p.stem.endswith("_label")}
    rows = []
    for w in m.itertuples():
        r = {"name": w.name, "aoi_id": w.aoi_id, "stack": w.name in tifs,
             "label_tif": (stacks / f"{w.name}_label.tif").exists(), "bounds_ok": None}
        if r["stack"] and {"xmin", "ymax"} <= set(m.columns):
            with rasterio.open(stacks / f"{w.name}.tif") as d:
                b = d.bounds
            r["bounds_ok"] = max(abs(b.left - w.xmin), abs(b.top - w.ymax)) <= tol_m
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["extra"] = sorted(tifs - set(m.name))
    return out


def main(argv=None, stacks: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    cfg = load_config()
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    stacks = stacks or Path(cfg["project"]["drive_root"]).parent / (cfg["project"]["gee_export_folder"] + args.tag)
    r = check(outputs / f"phase2{args.tag}_manifest.csv", stacks)
    print(r.groupby("aoi_id").agg(windows=("name", "count"), stacks=("stack", "sum"), labels=("label_tif", "sum"),
                                  bounds_ok=("bounds_ok", lambda s: f"{int(s.fillna(False).sum())}/{int(s.notna().sum())}")).to_string())
    bad = r[r.bounds_ok == False]  # noqa: E712
    extra = r.attrs["extra"]
    print(f"\n{len(r)} windows in manifest, {int(r["stack"].sum())} stacks found in {stacks}")
    if extra:
        print("stacks on Drive that the manifest does NOT contain (plan differs!):", extra[:10])
    if len(bad):
        print("bounds differ (plan differs!):", list(bad.name)[:10])
    ok = not extra and not len(bad)
    print("MATCH: the rebuilt manifest is the exported plan" if ok else "MISMATCH: do not export or train; send this output")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
