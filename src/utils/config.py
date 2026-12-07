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


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    usable = df[df["status"] != "excluded"]
    return (usable.groupby("proposed_split")
            .agg(n_aoi=("aoi_id", "count"), n_events=("event_id", "nunique"),
                 countries=("country", lambda s: ",".join(sorted(set(s)))))
            .reindex(["train", "val", "test"]))
