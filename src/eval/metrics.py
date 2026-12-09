"""Confusion-matrix accumulation and metrics (3-class and flood-vs-not 2x2), with strata."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

CLASSES = ("other", "permanent", "flood")
IGNORE = 255


def confusion(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None, k: int = 3) -> np.ndarray:
    m = y_true != IGNORE
    if mask is not None:
        m &= mask
    t, p = y_true[m].astype(np.int64), y_pred[m].astype(np.int64)
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def metrics_from_cm(cm: np.ndarray, names=CLASSES) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
    out = {"n_pixels": int(cm.sum()), "overall_accuracy": float(tp.sum() / cm.sum()) if cm.sum() else np.nan}
    for i, n in enumerate(names):
        out.update({f"iou_{n}": iou[i], f"f1_{n}": f1[i], f"precision_{n}": prec[i], f"recall_{n}": rec[i],
                    f"support_{n}": int(cm[i].sum())})
    out["miou"] = float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")
    return out


def to_binary(cm3: np.ndarray, positive: int = 2) -> np.ndarray:
    """3x3 -> 2x2 flood vs not-flood (rows = truth [not, flood], cols = prediction)."""
    neg = [i for i in range(cm3.shape[0]) if i != positive]
    return np.array([[cm3[np.ix_(neg, neg)].sum(), cm3[neg, positive].sum()],
                     [cm3[positive, neg].sum(), cm3[positive, positive]]])


class StrataAccumulator:
    """Accumulates confusion matrices for overall + named strata (AOI, label tier, urban/open, ...)."""

    def __init__(self):
        self.cms = defaultdict(lambda: np.zeros((3, 3), np.int64))

    def update(self, y_true, y_pred, strata: dict[str, np.ndarray | bool] | None = None, tags: dict[str, str] | None = None):
        self.cms[("all", "all")] += confusion(y_true, y_pred)
        for key, val in (tags or {}).items():                      # whole-patch tags, e.g. aoi_id
            self.cms[(key, val)] += confusion(y_true, y_pred)
        for key, masks in (strata or {}).items():                  # pixel masks, e.g. {"urban": {...}}
            for val, m in masks.items():
                self.cms[(key, val)] += confusion(y_true, y_pred, m)

    def table(self) -> list[dict]:
        rows = []
        for (key, val), cm in sorted(self.cms.items()):
            b = to_binary(cm)
            mb = metrics_from_cm(b, names=("not_flood", "flood"))
            rows.append({"stratum": key, "value": val, **metrics_from_cm(cm),
                         "bin_iou_flood": mb["iou_flood"], "bin_f1_flood": mb["f1_flood"],
                         "cm3": cm.tolist(), "cm2": b.tolist()})
        return rows
