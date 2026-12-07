"""Pure date logic for matching Sentinel-1 scenes to labels (no Earth Engine needed, unit-tested).

Why local time matters: Sentinel-1 descending passes over mainland SE Asia are at ~06:00
local time = ~23:00 UTC of the PREVIOUS day. GEE stores UTC, while UNOSAT / GISTDA /
Sentinel Asia products usually state the local date. So a "-1 day" offset in UTC is often
the very same scene.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone


def utc_and_local(ms: int, tz_hours: float = 7.0) -> tuple[datetime, datetime]:
    utc = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return utc, utc + timedelta(hours=tz_hours)


def dedupe_scenes(scenes: list[dict]) -> list[dict]:
    """One row per acquisition: GRD slices of the same pass share date, pass and orbit."""
    seen, out = set(), []
    for s in sorted(scenes, key=lambda s: s["utc"]):
        key = (s["local"].date(), s["pass"], s["rel_orbit"])
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def pre_window(post: date, onset: date | None, lo_hi_post: tuple[int, int],
               max_days_before_onset: int) -> tuple[date, date]:
    """Inclusive local-date window for pre-event images.

    With a known onset: [onset - max_days_before_onset, onset - 1].
    Without one: fall back to [post - hi, post - lo].
    """
    if onset is not None:
        return onset - timedelta(days=max_days_before_onset), onset - timedelta(days=1)
    lo, hi = lo_hi_post
    return post - timedelta(days=hi), post - timedelta(days=lo)


def match_offset(scene_local: date, label_date: date) -> int:
    return (scene_local - label_date).days
