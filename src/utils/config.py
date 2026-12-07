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


def validate_events(df: pd.DataFrame) -> list[str]:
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
