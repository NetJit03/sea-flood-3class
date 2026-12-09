"""Phase 4: baseline models, evaluated exactly like the U-Net (same patches, same metrics, same strata).

  otsu_global : water = post VV < Otsu threshold of pooled TRAIN pixels
  otsu_local  : water = post VV < Otsu threshold of each window (classic single-scene, unsupervised)
  change      : flood = (post - pre VV < t_diff) & (post VV < t_water); thresholds grid-searched on TRAIN
  rf          : per-pixel Random Forest on input set E (10 channels), class-balanced TRAIN sample
For the rule-based methods permanent water = JRC occurrence >= threshold, flood = water & not permanent.

NOTE: the label's permanent class IS defined by JRC >= threshold, so any method that receives JRC
(rule baselines, RF on set E, U-Net set E) gets permanent water almost for free. Compare methods on
the flood class and the 2x2 flood-vs-not matrix; the permanent class is only informative for
inputs without JRC (U-Net sets A-D).

Outputs: outputs/baselines/metrics_long.csv (method x split x stratum), outputs/baselines/params.json,
         <drive_root>/checkpoints/rf_setE.joblib
Usage:   python scripts/05_baselines.py [--methods otsu_global otsu_local change rf]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import build_inputs, decode  # noqa: E402
from src.eval.metrics import StrataAccumulator, confusion, metrics_from_cm, to_binary  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402

ALL = ["otsu_global", "otsu_local", "change", "rf"]


def load_split(root: Path, split: str):
    for f in sorted((root / split).glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        yield z["X"], z["Y"], json.loads(str(z["meta"]))


def rule_predict(water: np.ndarray, jrc: np.ndarray, thr_jrc: float) -> np.ndarray:
    pred = np.zeros(water.shape, np.uint8)
    pred[water] = 2
    pred[jrc >= thr_jrc] = 1
    return pred


def otsu(v: np.ndarray) -> float:
    from skimage.filters import threshold_otsu
    v = v[np.isfinite(v)]
    return float(threshold_otsu(np.clip(v, -30, 5))) if v.size > 100 else -18.0


def main(argv=None, patches_root: Path | None = None, out_dir: Path | None = None, ckpt_dir: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=ALL)
    ap.add_argument("--max-per-class", type=int, default=60000, help="TRAIN pixels per class for RF / grid search")
    args = ap.parse_args(argv)
    cfg = load_config()
    seed = cfg["train"]["seeds"][0]
    set_seed(seed)
    ex, bands = cfg["export"], cfg["export"]["bands"]
    thr_jrc = cfg["label"]["permanent_water"]["threshold_pct"]
    drive_root = Path(cfg["project"]["drive_root"])
    patches_root = patches_root or drive_root / "data" / "patches"
    out_dir = out_dir or ROOT / cfg["paths"]["outputs"] / "baselines"
    ckpt_dir = ckpt_dir or drive_root / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    chE = cfg["input_sets"]["E"]
    rng = np.random.default_rng(seed)

    # ---- TRAIN sample: class-balanced pixels (features of set E + raw post/diff VV for thresholds)
    per_win = max(args.max_per_class // 40, 500)
    feats, labs = [], []
    for X, Y, meta in load_split(patches_root, "train"):
        F = build_inputs(X, bands, ex, chE)                         # (N, C, H, W) physical units
        F = np.moveaxis(F, 1, -1).reshape(-1, len(chE))
        y = Y.reshape(-1)
        for k in (0, 1, 2):
            idx = np.flatnonzero(y == k)
            if idx.size:
                take = rng.choice(idx, size=min(per_win, idx.size), replace=False)
                feats.append(F[take]); labs.append(y[take])
    if not feats:
        print("No train patches - run scripts/04_make_patches.py first."); return 1
    Ftr, ytr = np.concatenate(feats), np.concatenate(labs)
    print("train sample per class:", {k: int((ytr == k).sum()) for k in (0, 1, 2)})
    ci = {c: i for i, c in enumerate(chE)}
    params = {"jrc_threshold": thr_jrc}

    if "otsu_global" in args.methods:
        params["otsu_global_vv_db"] = otsu(Ftr[:, ci["post_VV"]])
    if "change" in args.methods:
        best = (-1, None)
        for td in (1, 0, -0.5, -1, -1.5, -2, -3, -4, -5, -6, -8):
            for tw in (-10, -11, -12, -13, -14, -15, -16, -18, -20):
                water = (Ftr[:, ci["diff_VV"]] < td) & (Ftr[:, ci["post_VV"]] < tw)
                pred = rule_predict(water, Ftr[:, ci["jrc_occurrence"]], thr_jrc)
                iou = metrics_from_cm(confusion(ytr, pred))["iou_flood"]
                if np.nan_to_num(iou) > best[0]:
                    best = (iou, (td, tw))
        params["change_t_diff_db"], params["change_t_water_db"] = best[1]
        params["change_train_iou_flood"] = float(best[0])
        if best[1][0] in (1, -8) or best[1][1] in (-10, -20):
            print("WARNING: change-detection optimum on the edge of the search grid:", best[1])
    rf = None
    if "rf" in args.methods:
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        rf.fit(np.nan_to_num(Ftr), ytr)
        params["rf"] = {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5, "features": chE,
                        "train_pixels": int(len(ytr))}
        params["rf_feature_importance_impurity"] = dict(zip(chE, map(float, rf.feature_importances_)))
        try:
            import joblib
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(rf, ckpt_dir / "rf_setE.joblib")
        except Exception as e:  # noqa: BLE001
            print("could not save RF:", e)
    (out_dir / "params.json").write_text(json.dumps(params, indent=2))
    print("params:", json.dumps({k: v for k, v in params.items() if k != "rf_feature_importance_impurity"}, indent=1))

    # ---- evaluate on val and test (all patches, all pixels)
    rows = []
    for split in ("val", "test"):
        acc = {m: StrataAccumulator() for m in args.methods}
        for X, Y, meta in load_split(patches_root, split):
            d = decode(X, bands, ex)
            jrc, wc, nd = d["jrc_occurrence"], d["worldcover"], d["n_pre_dry"]
            strata = {"landcover": {"urban": wc == 50, "open": wc != 50},
                      "pre_image": {"dry": nd > 0, "no_dry_fallback": nd == 0}}
            tags = {"aoi": meta["aoi_id"], "label_quality": meta["label_quality"]}
            preds = {}
            if "otsu_global" in acc:
                preds["otsu_global"] = rule_predict(d["post_VV"] < params["otsu_global_vv_db"], jrc, thr_jrc)
            if "otsu_local" in acc:
                t = otsu(d["post_VV"][Y != 255])                     # one threshold per window
                preds["otsu_local"] = rule_predict(d["post_VV"] < t, jrc, thr_jrc)
            if "change" in acc:
                water = (d["diff_VV"] < params["change_t_diff_db"]) & (d["post_VV"] < params["change_t_water_db"])
                preds["change"] = rule_predict(water, jrc, thr_jrc)
            if rf is not None:
                F = np.moveaxis(build_inputs(X, bands, ex, chE), 1, -1).reshape(-1, len(chE))
                preds["rf"] = rf.predict(np.nan_to_num(F)).astype(np.uint8).reshape(Y.shape)
            for m, p in preds.items():
                acc[m].update(Y, p, strata=strata, tags=tags)
        for m, a in acc.items():
            for r in a.table():
                rows.append({"method": m, "split": split, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics_long.csv", index=False)
    show = df[df.stratum == "all"][["method", "split", "iou_flood", "f1_flood", "precision_flood", "recall_flood",
                                    "iou_permanent", "miou", "bin_f1_flood", "overall_accuracy"]]
    print("\n", show.round(3).to_string(index=False))
    print(f"\nSaved {out_dir / 'metrics_long.csv'} (strata: aoi, label_quality, landcover, pre_image)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
