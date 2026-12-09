"""Decode exported int16 stacks into model input channels (numpy only; shared by baselines and U-Net).

Stored bands (configs export.bands): post_VV, post_VH, pre_VV, pre_VH (dB x 100), dem (m),
hand (m x 10), slope (deg x 100), jrc_occurrence (%), worldcover (class), n_pre_dry (count).
Derived channels: diff_VV, diff_VH = post - pre (dB).
"""
from __future__ import annotations

import numpy as np

S1 = ("post_VV", "post_VH", "pre_VV", "pre_VH")
CHANNELS = ("post_VV", "post_VH", "pre_VV", "pre_VH", "diff_VV", "diff_VH",
            "dem", "hand", "slope", "jrc_occurrence")


def decode(x: np.ndarray, band_names: list[str], cfg_export: dict) -> dict[str, np.ndarray]:
    """x: (..., B, H, W) int16 -> dict of float32 physical arrays (S1 nodata -> NaN)."""
    b = {n: i for i, n in enumerate(band_names)}
    k, nod = cfg_export["db_scale_factor"], cfg_export["nodata"]
    out = {}
    for n in S1:
        v = x[..., b[n], :, :].astype(np.float32)
        v[x[..., b[n], :, :] == nod] = np.nan
        out[n] = v / k
    out["diff_VV"] = out["post_VV"] - out["pre_VV"]
    out["diff_VH"] = out["post_VH"] - out["pre_VH"]
    out["dem"] = x[..., b["dem"], :, :].astype(np.float32)
    out["hand"] = x[..., b["hand"], :, :].astype(np.float32) / cfg_export["hand_scale"]
    out["slope"] = x[..., b["slope"], :, :].astype(np.float32) / cfg_export["slope_scale"]
    out["jrc_occurrence"] = x[..., b["jrc_occurrence"], :, :].astype(np.float32)
    out["worldcover"] = x[..., b["worldcover"], :, :]
    out["n_pre_dry"] = x[..., b["n_pre_dry"], :, :]
    return out


def build_inputs(x: np.ndarray, band_names: list[str], cfg_export: dict, channels: list[str],
                 stats: dict | None = None) -> np.ndarray:
    """(N, B, H, W) int16 -> (N, C, H, W) float32, z-scored with `stats` if given; NaN -> 0."""
    d = decode(x, band_names, cfg_export)
    arrs = []
    for c in channels:
        v = d[c]
        if stats is not None:
            v = (v - stats[c]["mean"]) / (stats[c]["std"] + 1e-6)
        arrs.append(np.nan_to_num(v, nan=0.0))
    return np.stack(arrs, axis=-3).astype(np.float32)


def running_stats(samples: dict[str, list[np.ndarray]]) -> dict:
    """Mean/std per channel from lists of 1-D valid-pixel samples."""
    out = {}
    for c, parts in samples.items():
        v = np.concatenate(parts).astype(np.float64)
        v = v[np.isfinite(v)]
        out[c] = {"mean": float(v.mean()), "std": float(v.std()), "p01": float(np.percentile(v, 1)),
                  "p99": float(np.percentile(v, 99)), "n": int(v.size)}
    return out
