"""Build the 3-class label raster for one exported window (local, no Earth Engine; unit-tested).

0 = other, 1 = permanent water (JRC occurrence >= threshold), 2 = flood, 255 = ignore.
Flood = provider flood polygon AND NOT permanent water. Ignore = outside the analysed extent
or no Sentinel-1 data (post or pre) in the stack.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

OTHER, PERMANENT, FLOOD, IGNORE = 0, 1, 2, 255


def build_label(stack_path: str, label: gpd.GeoDataFrame, extent_ll, band_names: list[str],
                jrc_threshold: float, nodata: int, ignore_no_dry_pre: bool = False,
                return_polygon: bool = False):
    """Returns (y, profile) or, with return_polygon, (y, profile, polygon) where polygon is the raw
    provider flood mask (1 = inside a flood polygon, 255 = where y is ignore). Keeping it allows the
    flood/permanent split to be recomputed for other JRC thresholds without re-rasterising."""
    with rasterio.open(stack_path) as src:
        arr = src.read()
        profile = src.profile
        transform, shape, crs = src.transform, (src.height, src.width), src.crs
    b = {n: i for i, n in enumerate(band_names)}

    lab = label.to_crs(crs)
    lab = lab[lab.geometry.notna() & ~lab.geometry.is_empty]
    flood = rasterize(((g, 1) for g in lab.geometry.buffer(0)), out_shape=shape, transform=transform,
                      fill=0, dtype="uint8") if len(lab) else np.zeros(shape, "uint8")
    ext = gpd.GeoSeries([extent_ll], crs=4326).to_crs(crs).iloc[0]
    inside = rasterize([(ext, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8")

    s1_ok = np.ones(shape, bool)
    for n in ("post_VV", "post_VH", "pre_VV", "pre_VH"):
        s1_ok &= arr[b[n]] != nodata
    permanent = arr[b["jrc_occurrence"]] >= jrc_threshold

    y = np.full(shape, OTHER, np.uint8)
    y[permanent] = PERMANENT
    y[(flood == 1) & ~permanent] = FLOOD
    y[(inside == 0) | ~s1_ok] = IGNORE
    if ignore_no_dry_pre and "n_pre_dry" in b:      # sensitivity run: drop pixels whose pre image may be wet
        y[arr[b["n_pre_dry"]] == 0] = IGNORE

    out_profile = {**profile, "count": 1, "dtype": "uint8", "nodata": IGNORE, "compress": "deflate"}
    if return_polygon:
        poly = np.where(y == IGNORE, IGNORE, flood).astype(np.uint8)
        return y, {**out_profile, "count": 2}, poly
    return y, out_profile


def relabel(y: np.ndarray, polygon: np.ndarray, jrc: np.ndarray, threshold: float) -> np.ndarray:
    """Ground truth for another JRC threshold (sensitivity analysis), from the stored polygon mask."""
    out = np.full(y.shape, OTHER, np.uint8)
    perm = jrc >= threshold
    out[perm] = PERMANENT
    out[(polygon == 1) & ~perm] = FLOOD
    out[y == IGNORE] = IGNORE
    return out


def class_counts(y: np.ndarray) -> dict:
    return {"other": int((y == OTHER).sum()), "permanent": int((y == PERMANENT).sum()),
            "flood": int((y == FLOOD).sum()), "ignore": int((y == IGNORE).sum())}


def qa_stats(stack: np.ndarray, y: np.ndarray, band_names: list[str], nodata: int,
             pre_water_db: float, db_scale: float) -> dict:
    """Per-window quality checks reported next to the class counts.

    pre_water_in_flood : share of FLOOD pixels whose PRE image already looks like water
                         (pre VV < pre_water_db). High values flag stale JRC (e.g. reservoirs
                         built after 2021), a wrong onset date, or labels that include normal water.
    n_pre_dry_mean     : mean number of dry pre scenes per valid pixel (0 = fell back to all scenes).
    range_ok           : int16 values inside the clamped ranges and nodata only in S1 bands.
    """
    b = {n: i for i, n in enumerate(band_names)}
    flood = y == 2
    valid = y != 255
    pre_vv = stack[b["pre_VV"]].astype(float)
    out = {
        "pre_water_in_flood": float((pre_vv[flood] < pre_water_db * db_scale).mean()) if flood.any() else float("nan"),
        "n_pre_dry_mean": float(stack[b["n_pre_dry"]][valid].mean()) if "n_pre_dry" in b and valid.any() else float("nan"),
        "n_pre_dry_zero_frac": float((stack[b["n_pre_dry"]][valid] == 0).mean()) if "n_pre_dry" in b and valid.any() else float("nan"),
    }
    if "n_pre_dry" in b:
        nodry = stack[b["n_pre_dry"]] == 0
        out["n_pre_dry_zero_in_flood"] = float(nodry[flood].mean()) if flood.any() else float("nan")
        out["n_pre_dry_zero_in_other"] = float(nodry[y == 0].mean()) if (y == 0).any() else float("nan")
    s1 = [b[n] for n in ("post_VV", "post_VH", "pre_VV", "pre_VH")]
    other = [i for n, i in b.items() if i not in s1]
    s1v = stack[s1][stack[s1] != nodata]
    out["range_ok"] = bool((s1v.size == 0 or (s1v.min() >= -6000 and s1v.max() <= 3000))
                           and not (stack[other] == nodata).any())
    return out


def quicklook(stack: np.ndarray, y: np.ndarray, band_names: list[str], nodata: int, title: str, path: str) -> None:
    """4-panel PNG for visual QA: post VV, pre VV, label, pixels with no dry pre scene."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    b = {n: i for i, n in enumerate(band_names)}
    def db(n):
        a = stack[b[n]].astype(float) / 100
        a[stack[b[n]] == nodata] = np.nan
        return a
    lab = np.where(y == IGNORE, np.nan, y.astype(float))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4), constrained_layout=True)
    for a, img, t, kw in [
        (ax[0], db("post_VV"), "post VV (dB)", dict(cmap="gray", vmin=-25, vmax=0)),
        (ax[1], db("pre_VV"), "pre VV (dB)", dict(cmap="gray", vmin=-25, vmax=0)),
        (ax[2], lab, "label: other / permanent / flood (white = ignore)",
         dict(cmap=ListedColormap(["#d9d9d9", "#08519c", "#e6550d"]), vmin=-0.5, vmax=2.5, interpolation="nearest")),
        (ax[3], (stack[b["n_pre_dry"]] == 0).astype(float) if "n_pre_dry" in b else np.zeros_like(lab),
         "no dry pre scene (fallback = 1)", dict(cmap="Reds", vmin=0, vmax=1, interpolation="nearest")),
    ]:
        a.imshow(img, **kw); a.set_title(t, fontsize=9); a.set_axis_off()
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=80)
    plt.close(fig)
