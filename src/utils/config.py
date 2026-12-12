"""Load the project config and the event catalog, and check split integrity."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_EVENT_COLUMNS = [
    "aoi_id", "event_id", "country", "region", "event_name", "year",
    "post_date", "post_date_status", "onset_date", "onset_status", "label_source", "label_sensor", "label_url",
    "setting", "proposed_split", "status", "approx_lon", "approx_lat", "notes",
]
VALID_SPLITS = {"train", "val", "test", "exclude"}
VALID_STATUS = {"candidate", "to_search", "ready", "exported", "qa_passed", "excluded"}


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_events(path: str | Path = "configs/events.csv") -> pd.DataFrame:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return pd.read_csv(path, dtype={"post_date": str})


def _haversine_km(lon1, lat1, lon2, lat2) -> float:
    import math
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def validate_events(df: pd.DataFrame, min_split_distance_km: float = 50.0) -> list[str]:
    """Return a list of problems (empty list = catalog is consistent)."""
    problems: list[str] = []
    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]

    dup = df["aoi_id"][df["aoi_id"].duplicated()].tolist()
    if dup:
        problems.append(f"duplicate aoi_id: {dup}")

    bad_split = df.loc[~df["proposed_split"].isin(VALID_SPLITS), "aoi_id"].tolist()
    if bad_split:
        problems.append(f"invalid proposed_split for: {bad_split}")

    bad_status = df.loc[~df["status"].isin(VALID_STATUS), "aoi_id"].tolist()
    if bad_status:
        problems.append(f"invalid status for: {bad_status}")

    # Event-based split: every AOI of one event must sit in the same split
    n_splits = df.groupby("event_id")["proposed_split"].nunique()
    leaking = n_splits[n_splits > 1].index.tolist()
    if leaking:
        problems.append(f"event split leakage (AOIs of one event in different splits): {leaking}")

    # Storm-level grouping: AOIs of one storm (e.g. Podul 2019 in TH and LA, days apart and adjacent)
    # must share a split, otherwise neighbouring pixels of the same flood leak across splits
    if "storm_group" in df.columns:
        act = df[(df["status"] != "excluded") & (df["storm_group"].fillna("") != "")]
        ns = act.groupby("storm_group")["proposed_split"].nunique()
        bad = ns[ns > 1].index.tolist()
        if bad:
            problems.append(f"storm-group split leakage: {bad}")

    # Spatial separation: AOIs of different splits must not share a landscape
    # (e.g. Bolikhamxay 2025 in train would leak the Bolikhamxay 2024 val area)
    if {"approx_lon", "approx_lat"} <= set(df.columns):
        act = df[(df["status"] != "excluded") & df["proposed_split"].isin(["train", "val", "test"])]
        pts = act[["aoi_id", "proposed_split", "approx_lon", "approx_lat"]].astype({"approx_lon": float, "approx_lat": float})
        close = []
        for i, a in pts.iterrows():
            for j, b in pts.iterrows():
                if i < j and a.proposed_split != b.proposed_split:
                    d = _haversine_km(a.approx_lon, a.approx_lat, b.approx_lon, b.approx_lat)
                    if d < min_split_distance_km:
                        close.append(f"{a.aoi_id}({a.proposed_split})~{b.aoi_id}({b.proposed_split}) {d:.0f} km")
        if close:
            problems.append(f"AOIs of different splits closer than {min_split_distance_km} km: {close}")

    # AOIs marked ready or later must have a concrete single post date
    ready = df["status"].isin({"ready", "exported", "qa_passed"})
    no_date = df.loc[ready & ~df["post_date"].fillna("").str.fullmatch(r"\d{4}-\d{2}-\d{2}"), "aoi_id"].tolist()
    if no_date:
        problems.append(f"ready AOIs without a single YYYY-MM-DD post_date: {no_date}")

    return problems


# ---------------------------------------------------------------------------
# v2 catalog (configs/events_v2.csv): one train/val POOL split by grouped K-fold,
# plus a held-out TEST of news-confirmed events. v1 columns are kept unchanged.
# ---------------------------------------------------------------------------
V2_SPLITS = {"pool", "test", "exclude"}
V2_EXTRA_COLUMNS = ["split_v2", "utc_offset_h", "news_ref", "verify_todo", "priority"]


def load_events_v2(path: str | Path = "configs/events_v2.csv") -> pd.DataFrame:
    return load_events(path)


def _active(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["status"] != "excluded") & (df["split_v2"] != "exclude")]


def site_clusters(df: pd.DataFrame, km: float = 50.0, windows: pd.DataFrame | None = None) -> dict[str, str]:
    """Group AOIs that share a landscape: single-linkage on distance < km.

    Distance between two AOIs = min distance between their window centres when `windows`
    (columns aoi_id, lon, lat) has both AOIs, otherwise between their approx centres.
    Returns {aoi_id: cluster_id}; cluster_id = alphabetically first aoi_id of the cluster.
    Used as the GROUP of the K-fold, so the same place in different years never sits in
    both the training and the validation fold.
    """
    ids = df["aoi_id"].tolist()
    pts = {r.aoi_id: [(float(r.approx_lon), float(r.approx_lat))] for r in df.itertuples()}
    if windows is not None and len(windows):
        for a, g in windows.groupby("aoi_id"):
            if a in pts:
                pts[a] = list(zip(g["lon"].astype(float), g["lat"].astype(float)))
    parent = {a: a for a in ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = min(_haversine_km(x1, y1, x2, y2) for x1, y1 in pts[a] for x2, y2 in pts[b])
            if d < km:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return {a: find(a) for a in ids}


def validate_events_v2(df: pd.DataFrame, min_km: float = 50.0, pool_windows: pd.DataFrame | None = None,
                       min_test_aoi: int = 10) -> list[str]:
    """Problems in the v2 catalog (empty list = consistent).

    * split_v2 in {pool, test, exclude}; utc_offset_h numeric for active rows
    * no storm group in both pool and test (test events must be new storms)
    * every test AOI >= min_km from every pool AOI centre and, when given, every pool window centre
    * at least min_test_aoi active test AOIs
    """
    problems: list[str] = []
    missing = [c for c in REQUIRED_EVENT_COLUMNS + V2_EXTRA_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    dup = df["aoi_id"][df["aoi_id"].duplicated()].tolist()
    if dup:
        problems.append(f"duplicate aoi_id: {dup}")
    bad = df.loc[~df["split_v2"].isin(V2_SPLITS), "aoi_id"].tolist()
    if bad:
        problems.append(f"invalid split_v2 for: {bad}")
    bad_status = df.loc[~df["status"].isin(VALID_STATUS), "aoi_id"].tolist()
    if bad_status:
        problems.append(f"invalid status for: {bad_status}")

    act = _active(df)
    tz = pd.to_numeric(act["utc_offset_h"], errors="coerce")
    if tz.isna().any():
        problems.append(f"utc_offset_h missing/non-numeric for: {act.loc[tz.isna(), 'aoi_id'].tolist()}")

    sg = act[act["storm_group"].fillna("") != ""].groupby("storm_group")["split_v2"].nunique()
    shared = sg[sg > 1].index.tolist()
    if shared:
        problems.append(f"storm group in both pool and test: {shared}")

    pool, test = act[act.split_v2 == "pool"], act[act.split_v2 == "test"]
    close = []
    for t in test.itertuples():
        tx, ty = float(t.approx_lon), float(t.approx_lat)
        for p in pool.itertuples():
            d = _haversine_km(tx, ty, float(p.approx_lon), float(p.approx_lat))
            if d < min_km:
                close.append(f"{t.aoi_id}~{p.aoi_id} {d:.0f} km")
        if pool_windows is not None and len(pool_windows):
            d = min(_haversine_km(tx, ty, float(x), float(y)) for x, y in zip(pool_windows["lon"], pool_windows["lat"]))
            if d < min_km:
                close.append(f"{t.aoi_id}~pool window {d:.0f} km")
    if close:
        problems.append(f"test AOIs closer than {min_km} km to the pool: {close}")

    if len(test) < min_test_aoi:
        problems.append(f"only {len(test)} active test AOIs (< {min_test_aoi})")
    return problems


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    usable = df[df["status"] != "excluded"]
    return (usable.groupby("proposed_split")
            .agg(n_aoi=("aoi_id", "count"), n_events=("event_id", "nunique"),
                 countries=("country", lambda s: ",".join(sorted(set(s)))))
            .reindex(["train", "val", "test"]))
