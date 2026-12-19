"""Phase 9e: baselines under the v2 protocol (CPU only; DESIGN row 49).

Same pool, same excluded windows, same 10 folds as the U-Net CV, so the out-of-fold numbers compare
one to one. Parameters are fitted on the training folds only; for the test they are fitted once on
the whole pool and written to outputs/baselines_v2_params.json BEFORE the test is read.

  otsu_global : water = post VV < Otsu threshold of pooled training pixels
  otsu_local  : water = post VV < Otsu threshold of each window (unsupervised, no fitting)
  change      : flood = (post - pre VV < t_diff) & (post VV < t_water), grid search for flood IoU
  rf          : per-pixel Random Forest on input set E, class-balanced training sample
  rf_B, rf_D  : the same Random Forest on input sets B and D (same pixel sample; DESIGN row 52)
  RF output   : argmax class (method name as above) AND p(flood) cut at the threshold picked on the pooled
                out-of-fold histograms of the same seed, by the U-Net rule of row 44 (method name + "_t";
                DESIGN row 53). Repeat with --seed for the seed spread (files get a _s{seed} suffix).

  python scripts/14_baselines_v2.py cv --methods rf rf_B rf_D --seed 1337
  python scripts/14_baselines_v2.py seeds              # mean +- SD over the seeds run so far (cv and test)
  Rule methods: permanent = JRC occurrence >= 80, flood = water & not permanent.

  python scripts/14_baselines_v2.py cv                  # out-of-fold metrics -> outputs/baselines_v2_cv.csv
  python scripts/14_baselines_v2.py test                # fit on whole pool, lock, evaluate the v2 test once
  python scripts/14_baselines_v2.py cv --methods otsu_global otsu_local change   # skip the slow RF
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import PatchStore  # noqa: E402
from src.data.features import build_inputs, decode  # noqa: E402
from src.eval.metrics import confusion, metrics_from_cm  # noqa: E402
from src.train.cv import N_BINS, cm_at_threshold, flood_scores, joint_hist, pick_threshold  # noqa: E402
from src.utils import load_config  # noqa: E402

ALL = ["otsu_global", "otsu_local", "change", "rf", "rf_B", "rf_D"]


def rf_set(method: str) -> str:
    return "E" if method == "rf" else method.split("_")[1]


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def sample_pixels(store, idx, bands, ex, chE, per_patch: int, rng) -> tuple[np.ndarray, np.ndarray]:
    feats, labs = [], []
    for i in idx:
        F = np.moveaxis(build_inputs(store.X[i:i + 1], bands, ex, chE), 1, -1).reshape(-1, len(chE))
        y = store.Y[i].reshape(-1)
        for k in (0, 1, 2):
            ii = np.flatnonzero(y == k)
            if ii.size:
                take = rng.choice(ii, size=min(per_patch, ii.size), replace=False)
                feats.append(F[take]); labs.append(y[take])
    return np.concatenate(feats), np.concatenate(labs)


def fit(store, idx, cfg, methods, per_patch: int, seed: int) -> dict:
    b05 = _mod("05_baselines")
    ex, bands, chE = cfg["export"], cfg["export"]["bands"], cfg["input_sets"]["E"]
    thr_jrc = cfg["label"]["permanent_water"]["threshold_pct"]
    F, y = sample_pixels(store, idx, bands, ex, chE, per_patch, np.random.default_rng(seed))
    ci = {c: i for i, c in enumerate(chE)}
    P = {"jrc_threshold": thr_jrc, "n_train_pixels": int(len(y))}
    if "otsu_global" in methods:
        P["otsu_global_vv_db"] = b05.otsu(F[:, ci["post_VV"]])
    if "change" in methods:
        best = (-1.0, None)
        for td in (1, 0, -0.5, -1, -1.5, -2, -3, -4, -5, -6, -8):
            for tw in (-10, -11, -12, -13, -14, -15, -16, -18, -20):
                water = (F[:, ci["diff_VV"]] < td) & (F[:, ci["post_VV"]] < tw)
                iou = metrics_from_cm(confusion(y, b05.rule_predict(water, F[:, ci["jrc_occurrence"]], thr_jrc)))["iou_flood"]
                if np.nan_to_num(iou) > best[0]:
                    best = (float(iou), (td, tw))
        P["change_t_diff_db"], P["change_t_water_db"] = best[1]
        P["change_fit_iou_flood"] = best[0]
    for m in [m for m in methods if m.startswith("rf")]:
        from sklearn.ensemble import RandomForestClassifier
        chX = cfg["input_sets"][rf_set(m)]
        cols = [ci[c] for c in chX]                       # same sampled pixels, subset of the set-E features
        rf = RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        rf.fit(np.nan_to_num(F[:, cols]), y)
        P["_" + m] = rf
        P[m.replace("rf", "rf_importance", 1)] = dict(zip(chX, map(float, rf.feature_importances_)))
    return P


def predict(store, i, cfg, P, method) -> np.ndarray:
    b05 = _mod("05_baselines") if not hasattr(predict, "b05") else predict.b05
    predict.b05 = b05
    ex, bands = cfg["export"], cfg["export"]["bands"]
    d = decode(store.X[i], bands, ex)
    jrc, thr = d["jrc_occurrence"], P["jrc_threshold"]
    if method == "otsu_global":
        return b05.rule_predict(d["post_VV"] < P["otsu_global_vv_db"], jrc, thr)
    if method == "otsu_local":
        return b05.rule_predict(d["post_VV"] < P["otsu_local_by_window"][store.windows[i]], jrc, thr)
    if method == "change":
        return b05.rule_predict((d["diff_VV"] < P["change_t_diff_db"]) & (d["post_VV"] < P["change_t_water_db"]), jrc, thr)
    chX = cfg["input_sets"][rf_set(method)]
    F = np.moveaxis(build_inputs(store.X[i:i + 1], bands, ex, chX), 1, -1).reshape(-1, len(chX))
    return P["_" + method].predict(np.nan_to_num(F)).astype(np.uint8).reshape(store.Y[i].shape)


def rf_proba(store, i, cfg, P, method) -> np.ndarray:
    """(3, H, W) class probabilities of the RF (columns mapped by rf.classes_)."""
    ex, bands = cfg["export"], cfg["export"]["bands"]
    chX = cfg["input_sets"][rf_set(method)]
    F = np.moveaxis(build_inputs(store.X[i:i + 1], bands, ex, chX), 1, -1).reshape(-1, len(chX))
    rf = P["_" + method]
    pr = rf.predict_proba(np.nan_to_num(F))
    out = np.zeros((F.shape[0], 3), np.float32)
    out[:, rf.classes_.astype(int)] = pr
    return out.T.reshape((3,) + store.Y[i].shape)


def otsu_by_window(store, idx, cfg) -> dict:
    """One Otsu threshold per window from all its valid post-VV pixels (unsupervised)."""
    b05 = _mod("05_baselines")
    ex, bands = cfg["export"], cfg["export"]["bands"]
    out = {}
    for w in np.unique(store.windows[idx]):
        ii = [i for i in idx if store.windows[i] == w]
        v = np.concatenate([decode(store.X[i], bands, ex)["post_VV"][store.Y[i] != 255] for i in ii])
        out[w] = b05.otsu(v[np.isfinite(v)]) if np.isfinite(v).sum() > 100 else -15.0
    return out


def cm_row(method, key, cm) -> dict:
    met = metrics_from_cm(cm)
    return {"method": method, "key": key, **{f"flood_{a}": b for a, b in flood_scores(cm).items()},
            "iou_permanent": met["iou_permanent"], "iou_other": met["iou_other"], "miou": met["miou"],
            "cm": json.dumps(np.asarray(cm).astype(int).tolist())}


def evaluate(store, idx, cfg, P, methods, wc_band, urban, hists: dict | None = None) -> list[dict]:
    """Argmax confusion rows for every method; for RF methods also adds joint histograms to `hists`
    (method -> key -> (3, N_BINS, 2)) so that p(flood) can be cut at a threshold afterwards."""
    rows = []
    for m in methods:
        acc, hm = {}, {}
        for i in idx:
            y = store.Y[i]
            if m.startswith("rf"):
                pr = rf_proba(store, i, cfg, P, m)
                p = pr.argmax(0).astype(np.uint8)
            else:
                p = predict(store, i, cfg, P, m)
            u = store.X[i, wc_band] == urban
            keys = ["all", f"aoi__{store.aoi[i]}", f"prov__{store.meta[i].get('label_quality', 'na')}"]
            for k in keys:
                acc[k] = acc.get(k, 0) + confusion(y, p)
            for name, mask in (("stratum__urban", u), ("stratum__open", ~u)):
                acc[name] = acc.get(name, 0) + confusion(np.where(mask, y, 255), p)
            if m.startswith("rf") and hists is not None:
                h = joint_hist(pr[None], y[None])
                for k in keys:
                    hm[k] = hm.get(k, 0) + h
                for name, mask in (("stratum__urban", u), ("stratum__open", ~u)):
                    hm[name] = hm.get(name, 0) + joint_hist(pr[None], np.where(mask, y, 255)[None])
        rows += [cm_row(m, k, cm) for k, cm in acc.items()]
        if hm:
            d = hists.setdefault(m, {})
            for k, h in hm.items():
                d[k] = d.get(k, 0) + h
    return rows


def thresholded_rows(hists: dict, thresholds: dict) -> list[dict]:
    return [{**cm_row(m + "_t", k, cm_at_threshold(h, thresholds[m])), "threshold": thresholds[m]}
            for m, d in hists.items() if m in thresholds for k, h in d.items()]


def save_hists(path: Path, hists: dict, replace_methods) -> dict:
    """Merge into the npz at path (methods run now replace their old entries); returns the merged dict."""
    old = {}
    if path.exists():
        z = np.load(path)
        for key in z.files:
            m, k = key.split("::", 1)
            if m not in replace_methods:
                old.setdefault(m, {})[k] = z[key]
    old.update(hists)
    np.savez_compressed(path, **{f"{m}::{k}": h for m, d in old.items() for k, h in d.items()})
    return old


def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "test", "seeds"])
    ap.add_argument("--methods", nargs="*", default=ALL)
    ap.add_argument("--per-patch", type=int, default=60, help="training pixels per class per patch")
    ap.add_argument("--seed", type=int, default=None, help="pixel sample + RF seed (default cv.seed = 42; row 53)")
    args = ap.parse_args(argv)
    cfg = load_config()
    cv = _mod("12_cv_v2")
    drive = drive or Path(cfg["project"]["drive_root"])
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    seed = cfg["cv"]["seed"] if args.seed is None else args.seed
    sfx = "" if seed == cfg["cv"]["seed"] else f"_s{seed}"
    beta = cfg["train_v2"]["f_beta"]
    if args.cmd == "seeds":
        return seed_summary(outputs, cfg["cv"]["seed"], cv.FINAL_SEEDS)
    bands = cfg["export"]["bands"]
    wc_band, urban = bands.index("worldcover"), cfg["ancillary"]["worldcover"]["urban_class"]
    folds = pd.read_csv(outputs / "cv_v2_folds.csv", dtype={"aoi_id": str, "cv_group": str})
    excl = cv.read_excluded([outputs / "visual_check_exclude.csv", outputs / "visual_check_v2pool_exclude.csv"])
    pool = cv.pool_store(drive, folds, excl)
    fold_of = folds.set_index("aoi_id").fold.to_dict()
    pf = np.array([fold_of[a] for a in pool.aoi])
    print(f"pool: {len(pool)} patches, {len(set(pool.windows))} windows, {len(excl)} excluded")

    if args.cmd == "cv":
        rows, hists = [], {}
        for k in sorted(set(pf)):
            t0 = time.time()
            tr, va = np.flatnonzero(pf != k), np.flatnonzero(pf == k)
            P = fit(pool, tr, cfg, args.methods, args.per_patch, seed)
            if "otsu_local" in args.methods:
                P["otsu_local_by_window"] = otsu_by_window(pool, va, cfg)
            for r in evaluate(pool, va, cfg, P, args.methods, wc_band, urban, hists):
                rows.append({"fold": k, **r})
            print(f"  fold {k}: {time.time() - t0:.0f}s  change thresholds "
                  f"{P.get('change_t_diff_db')}/{P.get('change_t_water_db')} dB")
        df = pd.DataFrame(rows)
        pf_csv = outputs / f"baselines_v2_cv_per_fold{sfx}.csv"
        if pf_csv.exists():                      # keep methods fitted in an earlier run (e.g. adding rf_B, rf_D)
            old = pd.read_csv(pf_csv)
            df = pd.concat([old[~old.method.isin(args.methods)], df], ignore_index=True)
        df.to_csv(pf_csv, index=False)
        # pooled out-of-fold: sum confusion matrices over folds
        out = []
        for (m, key), g in df.groupby(["method", "key"]):
            cm = sum(np.array(json.loads(c)) for c in g.cm)
            met = metrics_from_cm(cm)
            out.append({"method": m, "key": key, **{f"flood_{a}": b for a, b in flood_scores(cm).items()},
                        "iou_permanent": met["iou_permanent"], "iou_other": met["iou_other"], "miou": met["miou"]})
        # RF p(flood) cut at the pooled out-of-fold F2 threshold of this seed (row 44 rule, row 53)
        hists = save_hists(outputs / f"baselines_v2_cv_rf_hists{sfx}.npz", hists, args.methods)
        thr_p = outputs / f"baselines_v2_rf_thresholds{sfx}.json"
        thr = json.loads(thr_p.read_text()) if thr_p.exists() else {}
        thr.update({m: pick_threshold(d["all"], beta) for m, d in hists.items() if m in args.methods})
        thr_p.write_text(json.dumps(thr, indent=2))
        out += [{k: v for k, v in r.items() if k != "cm"} for r in thresholded_rows(hists, thr)]
        res = pd.DataFrame(out)
        res.insert(0, "seed", seed)
        res.to_csv(outputs / f"baselines_v2_cv{sfx}.csv", index=False)
        print(f"\nRF thresholds (pooled OOF F2, seed {seed}): {thr}")
        print("\npooled out-of-fold (compare with cv_v2_summary.csv):")
        print(res[res.key == "all"].drop(columns=["key", "seed"]).round(3).to_string(index=False))
        return 0

    # test: fit on the whole pool, lock, then read the test once
    lock_p = outputs / f"baselines_v2_params{sfx}.json"
    rf_m = [m for m in args.methods if m.startswith("rf")]
    thr = {}
    if rf_m:
        thr_p = outputs / f"baselines_v2_rf_thresholds{sfx}.json"
        thr = json.loads(thr_p.read_text()) if thr_p.exists() else {}
        miss = [m for m in rf_m if m not in thr]
        if miss:
            raise SystemExit(f"no CV threshold for {miss} with seed {seed}: run `14_baselines_v2.py cv --methods "
                             f"{' '.join(miss)} --seed {seed}` first (row 53)")
        thr = {m: thr[m] for m in rf_m}
    P = fit(pool, np.arange(len(pool)), cfg, args.methods, args.per_patch, seed)
    lock = {k: v for k, v in P.items() if not k.startswith("_")}
    lock.update({"seed": seed, "rf_thresholds": thr})
    lock["locked_at"] = time.strftime("%Y-%m-%d %H:%M")
    if lock_p.exists():
        old = json.loads(lock_p.read_text())
        same = all(old.get(k) == lock.get(k) for k in lock if k != "locked_at" and not k.startswith("rf_importance"))
        if not same:
            raise SystemExit(f"{lock_p} exists with other parameters: the baseline test was already opened")
    else:
        lock_p.write_text(json.dumps(lock, indent=2))
    test = PatchStore(drive / "data" / "patches_v2test", "test")
    tidx = np.arange(len(test))
    if "otsu_local" in args.methods:
        P["otsu_local_by_window"] = otsu_by_window(test, tidx, cfg)
    hists = {}
    rows = evaluate(test, tidx, cfg, P, args.methods, wc_band, urban, hists)
    rows += thresholded_rows(hists, thr)
    res = pd.DataFrame(rows)
    res.insert(0, "seed", seed)
    t_csv = outputs / f"baselines_v2_test{sfx}.csv"
    if t_csv.exists():                           # keep methods evaluated in an earlier run
        old = pd.read_csv(t_csv)
        res = pd.concat([old[~old.method.str.replace("_t$", "", regex=True).isin(args.methods)], res], ignore_index=True)
    res.to_csv(t_csv, index=False)
    if hists:
        save_hists(outputs / f"baselines_v2_test_rf_hists{sfx}.npz", hists, args.methods)
    print(res[res.key == "all"].drop(columns=["key", "cm", "seed"]).round(3).to_string(index=False))
    print(f"\nSaved {lock_p.name}, {t_csv.name} (keys: all, aoi__, prov__, stratum__)")
    return 0


def seed_summary(outputs: Path, base_seed: int, seeds) -> int:
    """mean +- SD over the seeds found, for the cv and test result files (key == all)."""
    for kind in ("cv", "test"):
        parts = []
        for s in seeds:
            f = outputs / f"baselines_v2_{kind}{'' if s == base_seed else f'_s{s}'}.csv"
            if f.exists():
                d = pd.read_csv(f)
                d = d[d.key == "all"].copy()
                d["seed"] = s
                parts.append(d)
        if not parts:
            print(f"{kind}: no result files yet"); continue
        d = pd.concat(parts, ignore_index=True)
        num = ["flood_precision", "flood_recall", "flood_f2", "flood_f1", "flood_iou", "miou"]
        g = d.groupby("method")[num].agg(["mean", "std"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.insert(0, "n_seeds", d.groupby("method").seed.nunique())
        g.insert(1, "seeds", d.groupby("method").seed.apply(lambda x: ";".join(map(str, sorted(set(x))))))
        g.to_csv(outputs / f"baselines_v2_{kind}_seeds.csv")
        print(f"\n{kind}: mean +- SD over seeds\n" + g.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
