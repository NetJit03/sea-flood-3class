import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.labels import FLOOD, IGNORE, OTHER, PERMANENT, build_label, qa_stats  # noqa: E402
from src.data.windows import (drop_cross_split_overlaps, drop_overlaps_within_event, extent_from_rule,  # noqa: E402
                              make_windows, proportional_sample)
import pandas as pd  # noqa: E402

BANDS = ["post_VV", "post_VH", "pre_VV", "pre_VH", "dem", "hand", "slope", "jrc_occurrence", "worldcover", "n_pre_dry"]


def _extent_and_label():
    extent = box(100.0, 14.0, 100.5, 14.5)                      # ~55 x 55 km
    label = gpd.GeoDataFrame(geometry=[box(100.0, 14.0, 100.15, 14.15)], crs=4326)   # flood in SW corner
    return extent, label


def test_windows_capped_snapped_and_flood_first():
    extent, label = _extent_and_label()
    w = make_windows(label, extent, size_m=15000, min_flood_frac=0.01, max_per_aoi=5, n_low=2, res=10)
    assert 0 < len(w) <= 5
    assert (w.kind == "flood").sum() >= 1 and (w.kind == "low").sum() == 2
    assert w[w.kind == "flood"].flood_frac.min() >= w[w.kind == "low"].flood_frac.max()
    assert np.allclose(w.xmin % 10, 0) and np.allclose(w.ymin % 10, 0)
    assert w.epsg.iloc[0] == 32647


def test_small_extent_gets_one_centred_window():
    extent = box(101.40, 20.95, 101.47, 21.02)                   # ~7 x 8 km, smaller than one window
    label = gpd.GeoDataFrame(geometry=[box(101.42, 20.97, 101.45, 21.00)], crs=4326)
    w = make_windows(label, extent, size_m=15000, min_flood_frac=0.01, max_per_aoi=10, n_low=2)
    assert len(w) == 1 and w.flood_frac.iloc[0] > 0


def test_overlap_dropped_only_within_event():
    a = gpd.GeoDataFrame({"event_id": ["E1", "E1", "E2"]},
                         geometry=[box(0, 0, 1, 1), box(0.5, 0.5, 1.5, 1.5), box(0.5, 0.5, 1.5, 1.5)], crs=4326)
    kept = drop_overlaps_within_event(a)
    assert list(kept.index) == [0, 2]


def test_build_label_classes(tmp_path):
    h = w = 100
    tr = from_origin(660000, 1600000, 10, 10)                   # UTM 47N, 1 km x 1 km
    arr = np.zeros((len(BANDS), h, w), np.int16)
    arr[:4] = -1500                                              # valid S1 (dB*100)
    arr[BANDS.index("jrc_occurrence"), :, :20] = 95              # permanent water: left 20 columns
    arr[0, :5, :] = -32768                                       # no S1 data in top 5 rows
    p = tmp_path / "stack.tif"
    with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=len(BANDS), dtype="int16",
                       crs="EPSG:32647", transform=tr) as dst:
        dst.write(arr)
    # flood polygon covers columns 10..59 (overlaps permanent water in 10..19), rows 0..99
    flood_utm = gpd.GeoDataFrame(geometry=[box(660100, 1599000, 660600, 1600000)], crs=32647)
    extent_ll = gpd.GeoSeries([box(660000, 1599000, 660900, 1600000)], crs=32647).to_crs(4326).iloc[0]  # last 10 cols outside
    y, _ = build_label(str(p), flood_utm, extent_ll, BANDS, 80, -32768)
    r = 50
    assert y[r, 5] == PERMANENT
    assert y[r, 15] == PERMANENT                                 # flood polygon on permanent water stays permanent
    assert y[r, 30] == FLOOD
    assert y[r, 70] == OTHER
    assert y[r, 95] == IGNORE                                    # outside analysed extent
    assert (y[:5] == IGNORE).all()                               # no S1 data


def test_buffered_extent_excludes_far_area():
    label = gpd.GeoDataFrame(geometry=[box(100.00, 14.00, 100.02, 14.02)], crs=4326)      # ~2 km square
    footprint = box(99.5, 13.5, 101.0, 15.0)
    ext = extent_from_rule("S1footprint_x_labelbbox", None, label, footprint, near_flood_buffer_m=3000)
    from shapely.geometry import Point
    assert ext.contains(Point(100.01, 14.01))
    assert not ext.contains(Point(100.30, 14.30))                                      # ~40 km away -> ignore


def test_proportional_sample_keeps_prevalence():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"flood_frac": np.r_[np.zeros(80), rng.uniform(0.001, 0.009, 10), rng.uniform(0.3, 0.6, 10)]})
    s = proportional_sample(df, 10, seed=1)
    assert len(s) == 10
    assert (s.flood_frac == 0).sum() == 8                                              # 80 % of tiles have no flood


def test_cross_split_overlap_drops_train_not_test():
    w = gpd.GeoDataFrame({"split": ["train", "test", "val"], "epsg": [32647] * 3},
                         geometry=[box(0, 0, 1, 1), box(0.5, 0.5, 1.5, 1.5), box(5, 5, 6, 6)], crs=4326)
    kept = drop_cross_split_overlaps(w)
    assert set(kept.split) == {"test", "val"}


def test_storm_group_leakage_is_caught():
    from src.utils import load_events, validate_events
    ev = load_events()
    assert validate_events(ev) == []
    bad = ev.copy()
    i = bad.index[(bad.storm_group == "PODUL_2019") & (bad.status == "ready")][0]
    bad.loc[i, "proposed_split"] = "val"
    bad.loc[bad.event_id == bad.loc[i, "event_id"], "proposed_split"] = "val"           # keep event-level consistent
    assert any("storm-group" in p for p in validate_events(bad))


def test_qa_stats_flags_pre_water():
    stack = np.zeros((len(BANDS), 10, 10), np.int16)
    stack[:4] = -1000
    stack[BANDS.index("pre_VV"), :, :5] = -2200                                         # pre already water-like
    stack[BANDS.index("n_pre_dry")] = 3
    y = np.full((10, 10), FLOOD, np.uint8)
    q = qa_stats(stack, y, BANDS, -32768, -18, 100)
    assert abs(q["pre_water_in_flood"] - 0.5) < 1e-9 and q["n_pre_dry_mean"] == 3 and q["range_ok"]


def test_same_landscape_in_train_and_val_is_caught():
    from src.utils import load_events, validate_events
    ev = load_events()
    bad = ev.copy()
    bad.loc[bad.aoi_id == "LA_2025_BOLIKHAMXAI", "proposed_split"] = "train"     # same area as val Bolikhamxay 2024
    assert any("closer than" in p for p in validate_events(bad))


def test_ignore_no_dry_pre_option(tmp_path):
    h = w = 20
    arr = np.full((len(BANDS), h, w), -1500, np.int16)
    arr[BANDS.index("jrc_occurrence")] = 0
    arr[BANDS.index("n_pre_dry")] = 2
    arr[BANDS.index("n_pre_dry"), :, :5] = 0                                    # fallback pixels
    p = tmp_path / "s.tif"
    with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=len(BANDS), dtype="int16",
                       crs="EPSG:32647", transform=from_origin(660000, 1600000, 10, 10)) as dst:
        dst.write(arr)
    ext = gpd.GeoSeries([box(660000, 1599800, 660200, 1600000)], crs=32647).to_crs(4326).iloc[0]
    empty = gpd.GeoDataFrame(geometry=[], crs=32647)
    y0, _ = build_label(str(p), empty, ext, BANDS, 80, -32768, ignore_no_dry_pre=False)
    y1, _ = build_label(str(p), empty, ext, BANDS, 80, -32768, ignore_no_dry_pre=True)
    assert (y0[:, :5] == OTHER).all() and (y1[:, :5] == IGNORE).all() and (y1[:, 5:] == OTHER).all()
