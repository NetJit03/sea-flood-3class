"""Phase 9c helpers: grouped K-fold over landscape groups, curriculum difficulty, F2 threshold choice.

All of these use POOL data only. The v2 test (data/patches_v2test) is never read here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import decode

N_BINS = 100  # flood-probability histogram bins (width 0.01; was 0.05, DESIGN row 44 amendment)


def assign_folds(groups: pd.DataFrame, k: int, size_col: str = "n_patches", seed: int = 42) -> dict[str, int]:
    """groups: one row per cv_group with its size. Largest-first greedy into k folds of balanced size;
    with as many groups as folds this is leave-one-group-out. Returns {cv_group: fold}."""
    if len(groups) < k:
        raise ValueError(f"{len(groups)} groups < {k} folds")
    g = groups.sample(frac=1, random_state=seed).sort_values(size_col, ascending=False, kind="stable")
    load, out = np.zeros(k), {}
    for r in g.itertuples():
        empty = np.flatnonzero(load == 0)
        f = int(empty[0]) if len(empty) else int(np.argmin(load))
        out[r.cv_group] = f
        load[f] += getattr(r, size_col)
    return out


def window_difficulty(X: np.ndarray, Y: np.ndarray, windows: np.ndarray, bands, cfg_export, idx=None,
                      t_water_db: float = -14.0, t_darken_db: float = -3.0, vh_dark_db: float = -22.0) -> pd.Series:
    """Per window: share of labelled flood pixels WITHOUT a SAR water signal in VV or VH (0 = easy).
    Same form as the diagnostics/visual check (DESIGN rows 25, 27) with FIXED thresholds (not tuned on any fold). Windows with < 500 flood pixels get
    the median (they teach mostly 'other', neither easy nor hard)."""
    idx = np.arange(len(Y)) if idx is None else np.asarray(idx)   # indices, so X is never copied (RAM)
    rows = {}
    wsub = windows[idx]
    for w in np.unique(wsub):
        fl = vis = 0
        for i in idx[wsub == w]:
            y = Y[i]
            m = y == 2
            if not m.any():
                continue
            d = decode(X[i], bands, cfg_export)
            seen = ((d["post_VV"] < t_water_db) | (d["post_VV"] - d["pre_VV"] < t_darken_db) |
                    (d["post_VH"] < vh_dark_db) | (d["post_VH"] - d["pre_VH"] < t_darken_db))
            fl += int(m.sum()); vis += int((seen & m).sum())
        rows[w] = (1 - vis / fl) if fl >= 500 else np.nan
    s = pd.Series(rows, name="invisible_frac")
    return s.fillna(s.median() if s.notna().any() else 0.5)


def curriculum_weights(win_of_patch: np.ndarray, difficulty: pd.Series, epoch: int, n_warm: int,
                       hard_share: float = 0.2) -> np.ndarray:
    """Sampling weight per patch. Epochs < n_warm: windows in the easier half get (1 - hard_share) of the
    probability mass, the harder half hard_share (hard examples mixed in, as the user asked); later: uniform."""
    if epoch >= n_warm:
        return np.ones(len(win_of_patch))
    easy = set(difficulty[difficulty <= difficulty.median()].index)
    is_easy = np.array([w in easy for w in win_of_patch])
    n_e, n_h = max(is_easy.sum(), 1), max((~is_easy).sum(), 1)
    return np.where(is_easy, (1 - hard_share) / n_e, hard_share / n_h)


def joint_hist(prob: np.ndarray, y: np.ndarray) -> np.ndarray:
    """prob (N,3,H,W), y (N,H,W) -> int64 (3, N_BINS, 2): true class x p_flood bin x (other/permanent larger).
    Enough to rebuild the full 3-class confusion matrix at any threshold on a bin edge."""
    m = y != 255
    t = y[m].astype(np.int64)
    b = np.clip((prob[:, 2][m] * N_BINS).astype(np.int64), 0, N_BINS - 1)
    r = (prob[:, 1][m] > prob[:, 0][m]).astype(np.int64)
    return np.bincount((t * N_BINS + b) * 2 + r, minlength=3 * N_BINS * 2).reshape(3, N_BINS, 2)


def cm_at_threshold(h: np.ndarray, t: float) -> np.ndarray:
    """3x3 confusion (rows truth) when flood is predicted for p_flood >= t (t on a bin edge, 0 < t < 1)."""
    b = int(round(t * N_BINS))
    cm = np.zeros((3, 3), np.int64)
    cm[:, 2] = h[:, b:, :].sum((1, 2))
    cm[:, 0] = h[:, :b, 0].sum(1)
    cm[:, 1] = h[:, :b, 1].sum(1)
    return cm


def flood_scores(cm: np.ndarray, beta: float = 2.0) -> dict:
    tp, fp, fn = cm[2, 2], cm[:, 2].sum() - cm[2, 2], cm[2].sum() - cm[2, 2]
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    fb = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec) if (tp and prec + rec) else 0.0
    return {"precision": prec, "recall": rec, f"f{beta:g}": fb, "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else np.nan}


def threshold_table(h: np.ndarray, beta: float = 2.0) -> pd.DataFrame:
    return pd.DataFrame([{"threshold": b / N_BINS, **flood_scores(cm_at_threshold(h, b / N_BINS), beta)}
                         for b in range(1, N_BINS)])


def pick_threshold(h: np.ndarray, beta: float = 2.0) -> float:
    """Bin edge with the highest flood F-beta; ties -> the lower threshold (recall first)."""
    t = threshold_table(h, beta)
    return float(t.loc[t[f"f{beta:g}"].idxmax(), "threshold"])


def predict_with_threshold(prob: np.ndarray, t: float) -> np.ndarray:
    """prob (N,3,H,W): flood where p_flood >= t, else the larger of other/permanent."""
    rest = np.where(prob[:, 1] > prob[:, 0], 1, 0)
    return np.where(prob[:, 2] >= t, 2, rest).astype(np.uint8)
