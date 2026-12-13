import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_events_v2, site_clusters, validate_events_v2  # noqa: E402

V2 = "configs/events_v2.csv"


def test_v2_catalog_is_consistent():
    assert validate_events_v2(load_events_v2(V2)) == []


def test_v1_catalog_untouched_and_all_v1_active_aois_in_pool():
    v1 = pd.read_csv("configs/events.csv", dtype=str).fillna("")
    v2 = load_events_v2(V2).fillna("").set_index("aoi_id")
    for r in v1[v1.status == "ready"].itertuples():
        assert v2.loc[r.aoi_id, "split_v2"] == "pool", r.aoi_id


def test_storm_shared_between_pool_and_test_is_caught():
    ev = load_events_v2(V2).fillna("")
    bad = ev.copy()
    bad.loc[bad.aoi_id == "VN_2025_NGHEAN", "storm_group"] = "YAGI_2024"
    assert any("storm group in both" in p for p in validate_events_v2(bad))


def test_test_aoi_near_pool_is_caught():
    ev = load_events_v2(V2).fillna("")
    bad = ev.copy()
    i = bad.index[bad.aoi_id == "LA_2025_VIENTIANE"][0]
    bad.loc[i, "split_v2"] = "test"
    bad.loc[i, "storm_group"] = "NEW_STORM"
    assert any("closer than" in p for p in validate_events_v2(bad))


def test_pool_window_distance_is_used():
    ev = load_events_v2(V2).fillna("")
    t = ev[ev.aoi_id == "TH_2026_PRACHINBURI"].iloc[0]
    win = pd.DataFrame({"aoi_id": ["X"], "lon": [float(t.approx_lon) + 0.1], "lat": [float(t.approx_lat)]})
    assert any("pool window" in p for p in validate_events_v2(ev, pool_windows=win))


def test_site_clusters_join_same_landscape_other_year():
    ev = load_events_v2(V2).fillna("")
    act = ev[(ev.status != "excluded") & (ev.split_v2 == "pool")]
    cl = site_clusters(act)
    assert cl["LA_2024_VIENTIANE"] == cl["LA_2025_VIENTIANE"]
    assert cl["LA_2024_BOLIKHAMXAY"] == cl["LA_2025_BOLIKHAMXAI"]
    assert cl["TH_2019_UBON"] != cl["LA_2019_SALAVAN"]


def test_row_tz_reads_per_aoi_offset():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gee"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("s1chk", Path(__file__).resolve().parents[1] / "gee" / "00_check_s1_availability.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = {"sentinel1": {"local_utc_offset_hours": 7}}

    class R:
        utc_offset_h = "6.5"
    assert m.row_tz(R, cfg) == 6.5

    class R2:
        utc_offset_h = ""
    assert m.row_tz(R2, cfg) == 7.0
    assert m.RANGE.fullmatch("2025-10-08/2025-10-12")


def test_annhon_row_was_moved_inside_the_fpm():
    r = load_events_v2(V2).fillna("").set_index("aoi_id").loc["VN_2025_ANNHON"]
    assert 13.12 < float(r.approx_lat) < 16.40 and r.label_file and r.post_date == "2025-11-20"


def _gee_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp02", Path(__file__).resolve().parents[1] / "gee" / "02_export_windows.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v2_export_selects_locked_test_rows_with_labels_only():
    m = _gee_mod()
    ev = load_events_v2(V2).fillna("")
    sel = m.select_rows(ev, "test")
    assert set(sel.split_v2) == {"test"} and (sel.label_file != "").all() and (sel.status != "excluded").all()
    assert "TH_2026_BKK_EAST" in set(sel.aoi_id) and "VN_2025_ANNHON" not in set(sel.aoi_id)
    v1 = pd.read_csv("configs/events.csv", dtype=str).fillna("")
    assert set(m.select_rows(v1).status) == {"ready"}


def test_split_of_and_tz_for_v2_rows():
    m = _gee_mod()
    ev = load_events_v2(V2).fillna("").set_index("aoi_id", drop=False)
    r = next(ev.loc[["MM_2026_HINTHADA"]].itertuples(index=False))
    assert m.split_of(r) == "test"
    assert m.chk.row_tz(r, {"sentinel1": {"local_utc_offset_hours": 7}}) == 6.5
