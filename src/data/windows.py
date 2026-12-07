"""Cut each AOI into square export windows (pure geometry, no Earth Engine; unit-tested).

Why windows: analysed extents range from 60 km2 to ~96,000 km2. Exporting whole extents at
10 m is impossible on free Drive storage and would let one AOI dominate training. Each AOI is
therefore tiled on a UTM grid; we keep the most flooded tiles (capped per AOI) plus a few
low-flood tiles so the model also sees dry land and permanent water.
"""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.ops import unary_union


def utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def make_windows(label: gpd.GeoDataFrame, extent_ll, size_m: float, min_flood_frac: float,
                 max_per_aoi: int, n_low: int, seed: int = 42, res: float = 10.0,
                 min_valid_frac: float = 0.5, mode: str = "top") -> gpd.GeoDataFrame:
    """Tile `extent_ll` (shapely geometry in EPSG:4326) into size_m x size_m UTM windows.

    Returns windows (in the UTM CRS) with columns:
    win_id, kind ('flood' | 'low'), valid_frac, flood_frac, xmin, ymin, xmax, ymax, epsg.
    Window edges are snapped to the `res` grid so GEE exports and local rasters align exactly.
    """
    c = extent_ll.centroid
    epsg = utm_epsg(c.x, c.y)
    ext = gpd.GeoSeries([extent_ll], crs=4326).to_crs(epsg).iloc[0]
    lab = label.to_crs(epsg)
    lab = lab[~lab.geometry.is_empty & lab.geometry.notna()].copy()
    lab["geometry"] = lab.geometry.buffer(0)          # repair invalid polygons from raster polygonising
    sidx = lab.sindex

    minx, miny, maxx, maxy = ext.bounds
    x0 = math.floor(minx / res) * res
    y0 = math.floor(miny / res) * res
    rows = []
    for x in np.arange(x0, maxx, size_m):
        for y in np.arange(y0, maxy, size_m):
            cell = box(x, y, x + size_m, y + size_m)
            valid = cell.intersection(ext).area / cell.area
            if valid < min_valid_frac:
                continue
            hit = sidx.query(cell, predicate="intersects")
            flood = 0.0
            if len(hit):
                inter = lab.geometry.iloc[hit].intersection(cell.intersection(ext))
                flood = min(inter.area.sum() / cell.area, 1.0)
            rows.append((x, y, valid, flood))
    if not rows and not ext.is_empty:
        # extent smaller than one window (e.g. Luang Namtha, 60 km2): one window centred on it
        cx, cy = ext.centroid.x, ext.centroid.y
        x = math.floor((cx - size_m / 2) / res) * res
        y = math.floor((cy - size_m / 2) / res) * res
        cell = box(x, y, x + size_m, y + size_m)
        hit = sidx.query(cell, predicate="intersects")
        flood = min(lab.geometry.iloc[hit].intersection(cell.intersection(ext)).area.sum() / cell.area, 1.0) if len(hit) else 0.0
        rows.append((x, y, cell.intersection(ext).area / cell.area, flood))
        min_flood_frac = min(min_flood_frac, flood) if flood > 0 else min_flood_frac
    if not rows:
        return gpd.GeoDataFrame(columns=["win_id", "kind", "valid_frac", "flood_frac", "geometry"],
                                geometry="geometry", crs=epsg)

    df = pd.DataFrame(rows, columns=["xmin", "ymin", "valid_frac", "flood_frac"])
    df["xmax"], df["ymax"] = df.xmin + size_m, df.ymin + size_m
    aoi_mean_flood = float(df.flood_frac.mean())
    if mode == "top":            # TRAIN: most-flooded tiles + a few low-flood tiles
        flooded = df[df.flood_frac >= min_flood_frac].sort_values("flood_frac", ascending=False)
        n_flood = max(max_per_aoi - n_low, 0)
        pick_f = flooded.head(n_flood).assign(kind="flood")
        low = df[df.flood_frac < min_flood_frac]
        n_l = min(n_low + max(n_flood - len(pick_f), 0), len(low), max_per_aoi - len(pick_f))
        pick_l = low.sample(n=n_l, random_state=seed).assign(kind="low") if n_l > 0 else low.head(0).assign(kind="low")
        out = pd.concat([pick_f, pick_l], ignore_index=True)
    elif mode == "proportional":  # VAL/TEST: keep the AOI's real flood prevalence (no top-k bias)
        out = proportional_sample(df, max_per_aoi, seed).assign(kind="eval")
    else:
        raise ValueError(f"unknown mode {mode!r}")
    out["aoi_mean_flood_frac"] = aoi_mean_flood
    out["win_id"] = [f"w{i:02d}" for i in range(len(out))]
    out["epsg"] = epsg
    geom = [box(r.xmin, r.ymin, r.xmax, r.ymax) for r in out.itertuples()]
    return gpd.GeoDataFrame(out, geometry=geom, crs=epsg)[
        ["win_id", "kind", "valid_frac", "flood_frac", "aoi_mean_flood_frac", "xmin", "ymin", "xmax", "ymax", "epsg", "geometry"]]


FLOOD_BINS = [-1, 0.0, 0.01, 0.05, 0.20, 1.01]   # none | <1% | 1-5% | 5-20% | >20% flood


def proportional_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified sample of n tiles whose flood-fraction bins keep the proportions of ALL tiles
    (largest-remainder allocation). If the AOI has <= n tiles, all tiles are returned."""
    if len(df) <= n:
        return df.copy()
    b = pd.cut(df.flood_frac, FLOOD_BINS, labels=False)
    share = b.value_counts(normalize=True) * n
    alloc = share.astype(int)
    for k in (share - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    parts = [df[b == k].sample(n=int(m), random_state=seed) for k, m in alloc.items() if m > 0]
    return pd.concat(parts).sort_values("flood_frac", ascending=False)


def drop_overlaps_within_event(wins: gpd.GeoDataFrame, group_col: str = "event_id") -> gpd.GeoDataFrame:
    """Within one event_id, drop windows that overlap an already-kept window (keeps order).

    Prevents the same pixels entering twice from neighbouring AOIs of the same event
    (e.g. two UNOSAT products whose analysed extents overlap). Different events may overlap.
    """
    keep = []
    for _, grp in wins.to_crs(4326).groupby(group_col, sort=False):
        kept_geoms = []
        for idx, r in grp.iterrows():
            g = r.geometry.buffer(-1e-6)
            if any(g.intersects(k) for k in kept_geoms):
                continue
            kept_geoms.append(r.geometry)
            keep.append(idx)
    return wins.loc[sorted(keep)]


def extent_from_rule(rule: str, extent_gdf: gpd.GeoDataFrame | None, label: gpd.GeoDataFrame,
                     s1_footprint_ll, aoi_bbox: str = "", near_flood_buffer_m: float = 3000.0):
    """Final analysed extent in EPSG:4326.

    analysis_extent_file    : provider's analysed-area polygon ∩ S1 footprint ∩ aoi_bbox.
    S1footprint_x_labelbbox : providers that publish no analysed area (ARIA, EOS-RS, AIT). We only
                              trust "no flood" close to mapped flood, so the extent is the flood
                              polygons buffered by near_flood_buffer_m (∩ label bbox ∩ S1 footprint
                              ∩ aoi_bbox). Pixels further away become ignore (255), never "other".
    """
    if rule == "analysis_extent_file":
        ext = unary_union(extent_gdf.to_crs(4326).geometry.buffer(0))
    elif rule == "S1footprint_x_labelbbox":
        lab = label.to_crs(4326)
        c = box(*lab.total_bounds).centroid
        epsg = utm_epsg(c.x, c.y)
        buf = unary_union(label.to_crs(epsg).geometry.buffer(0).buffer(near_flood_buffer_m)).simplify(20)
        ext = gpd.GeoSeries([buf], crs=epsg).to_crs(4326).iloc[0].intersection(box(*lab.total_bounds))
    else:
        raise ValueError(f"unknown extent_rule {rule!r}")
    ext = ext.intersection(s1_footprint_ll)
    if aoi_bbox:
        ext = ext.intersection(box(*[float(v) for v in aoi_bbox.split(",")]))
    return ext


SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def drop_cross_split_overlaps(wins: gpd.GeoDataFrame, min_gap_m: float = 0.0) -> gpd.GeoDataFrame:
    """Remove windows that overlap (or lie within min_gap_m of) a window of a MORE protected split.

    Priority test > val > train: evaluation windows are never removed; a train window touching a
    test/val window is dropped. Guards against spatial leakage between splits (e.g. neighbouring
    provinces mapped from the same storm).
    """
    w = wins.copy()
    w["_p"] = w["split"].map(SPLIT_PRIORITY)
    keep = []
    for idx, r in w.sort_values("_p").iterrows():
        g = r.geometry
        clash = False
        for k in keep:
            kr = w.loc[k]
            if kr["_p"] < r["_p"]:
                if min_gap_m > 0:
                    gm = gpd.GeoSeries([g, kr.geometry], crs=w.crs).to_crs(int(r.epsg))
                    clash = gm.iloc[0].distance(gm.iloc[1]) < min_gap_m
                else:
                    clash = g.buffer(-1e-6).intersects(kr.geometry)
                if clash:
                    break
        if not clash:
            keep.append(idx)
    return wins.loc[sorted(keep)]
