"""Phase 6: evaluate every finished U-Net run on VAL and TEST (test is used here only), next to the baselines.

For each run (outputs/runs/*/result.json + checkpoints/<run>/best.pt):
  * 3x3 and 2x2 (flood vs not) confusion matrices, IoU/F1/precision/recall, mIoU, overall accuracy
  * strata: AOI, label-quality tier, urban vs open (WorldCover 50), dry vs fallback pre image
  * JRC-threshold sensitivity: ground truth recomputed for 70 % and 90 % from the stored polygon band
  * one-vs-rest ROC / AUC on a fixed random sample of labelled pixels (RF probabilities as reference)
Figures (Drive outputs/figures): loss curves, ablation bars, learning curve, ROC, confusion matrices.

Usage (Colab GPU):  python scripts/07_evaluate.py [--runs unet_C_s42_aoiall ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import PatchDataset, PatchStore  # noqa: E402
from src.data.features import build_inputs, decode  # noqa: E402
from src.data.labels import relabel  # noqa: E402
from src.eval.metrics import CLASSES, StrataAccumulator  # noqa: E402
from src.utils import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("tr", ROOT / "scripts" / "06_train_unet.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)   # reuse build_model() and find_stats()


@torch.no_grad()
def predict(model, store, cfg, channels, stats, device, bs=16):
    ds = PatchDataset(store, cfg["export"]["bands"], cfg["export"], channels, stats, None)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    probs = []
    model.eval()
    for x, _ in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = model(x.to(device)).float().softmax(1)
        probs.append(p.half().cpu().numpy())
    return np.concatenate(probs)                                    # (N, 3, H, W) float16


def strata_of(store, cfg, i0, i1):
    d = decode(store.X[i0:i1], cfg["export"]["bands"], cfg["export"])
    return d, {"landcover": {"urban": d["worldcover"] == 50, "open": d["worldcover"] != 50},
               "pre_image": {"dry": d["n_pre_dry"] > 0, "no_dry_fallback": d["n_pre_dry"] == 0}}


def evaluate_store(probs, store, cfg, thr_main, sens_thr, rng, n_roc):
    acc = StrataAccumulator()
    sens = {t: StrataAccumulator() for t in sens_thr}
    pred = probs.argmax(1).astype(np.uint8)
    for i in range(len(store)):                                    # per patch: tags differ per window
        d, strata = strata_of(store, cfg, i, i + 1)
        m = store.meta[i]
        acc.update(store.Y[i:i + 1], pred[i:i + 1], strata=strata, tags={"aoi": m["aoi_id"], "label_quality": m["label_quality"]})
        for t in sens_thr:
            yt = relabel(store.Y[i:i + 1], store.P[i:i + 1], d["jrc_occurrence"], t)
            sens[t].update(yt, pred[i:i + 1])
    valid = np.flatnonzero(store.Y.reshape(-1) != 255)
    take = rng.choice(valid, size=min(n_roc, valid.size), replace=False)
    p_s = np.moveaxis(probs, 1, -1).reshape(-1, 3)[take].astype(np.float32)
    return acc, sens, store.Y.reshape(-1)[take], p_s, take


def roc_auc(y, p) -> tuple[dict, dict]:
    from sklearn.metrics import roc_auc_score, roc_curve
    aucs, curves = {}, {}
    for k, n in enumerate(CLASSES):
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            aucs[n] = float(roc_auc_score(yk, p[:, k]))
            fpr, tpr, _ = roc_curve(yk, p[:, k])
            idx = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
            curves[n] = (fpr[idx], tpr[idx])
    return aucs, curves


def main(argv=None, patches_root=None, runs_root=None, ckpt_root=None, out_dir=None, fig_dir=None, stats_path=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--n-roc", type=int, default=300000)
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = Path(cfg["project"]["drive_root"])
    patches_root = patches_root or drive / "data" / "patches"
    runs_root = runs_root or drive / "outputs" / "runs"
    ckpt_root = ckpt_root or drive / "checkpoints"
    out_dir = out_dir or ROOT / cfg["paths"]["outputs"] / "eval"
    fig_dir = fig_dir or drive / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads((stats_path or tr.find_stats(cfg)).read_text())
    thr = cfg["label"]["permanent_water"]["threshold_pct"]
    sens_thr = [t for t in cfg["label"]["permanent_water"]["sensitivity_pct"] if t != thr]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {r.parent.name: json.loads(r.read_text()) for r in sorted(runs_root.glob("*/result.json"))}
    names = args.runs or list(results)
    stores = {s: PatchStore(patches_root, s) for s in ("val", "test") if (patches_root / s).exists()}
    rows, auc_rows, curves = [], [], {}
    for name in names:
        res = results[name]
        ck = torch.load(ckpt_root / name / "best.pt", map_location=device, weights_only=False)
        model = tr.build_model(cfg, len(ck["channels"]), pretrained=False).to(device)
        model.load_state_dict(ck["model"])
        for split, store in stores.items():
            rng = np.random.default_rng(0)                          # same ROC pixels for every run
            probs = predict(model, store, cfg, ck["channels"], stats, device)
            acc, sens, y_s, p_s, _ = evaluate_store(probs, store, cfg, thr, sens_thr, rng, args.n_roc)
            for r in acc.table():
                rows.append({"method": name, "split": split, "jrc_gt_threshold": thr, **_runinfo(res), **r})
            for t, a in sens.items():
                r = [x for x in a.table() if x["stratum"] == "all"][0]
                rows.append({"method": name, "split": split, "jrc_gt_threshold": t, **_runinfo(res), **r})
            aucs, cv = roc_auc(y_s, p_s)
            auc_rows.append({"method": name, "split": split, **{f"auc_{k}": v for k, v in aucs.items()}})
            curves[(name, split)] = cv
            print(f"{name:24s} {split:4s} IoU_flood {[x for x in acc.table() if x['stratum'] == 'all'][0]['iou_flood']:.3f} "
                  f"AUC_flood {aucs.get('flood', float('nan')):.3f}")
        del model; torch.cuda.empty_cache() if device.type == "cuda" else None

    curves.update(_rf_roc(cfg, stores, drive / "checkpoints" / "rf_setE.joblib", args.n_roc, auc_rows))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics_long.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(out_dir / "roc_auc.csv", index=False)
    summary = _summary(df, pd.DataFrame(auc_rows), ROOT / cfg["paths"]["outputs"] / "baselines" / "metrics_long.csv", thr)
    summary.to_csv(out_dir / "summary_main.csv", index=False)
    print("\n", summary.round(3).to_string(index=False))
    _figures(df, results, runs_root, curves, fig_dir)
    print(f"\nSaved {out_dir}/metrics_long.csv, roc_auc.csv, summary_main.csv; figures -> {fig_dir}")
    return 0


def _runinfo(res):
    return {"input_set": res["input_set"], "seed": res["seed"], "n_train_aoi": res["n_train_aoi"],
            "best_epoch": res["best_epoch"]}


def _rf_roc(cfg, stores, path, n_roc, auc_rows):
    out = {}
    if not path.exists():
        return out
    import joblib
    rf = joblib.load(path)
    chE = cfg["input_sets"]["E"]
    for split, store in stores.items():
        rng = np.random.default_rng(0)
        valid = np.flatnonzero(store.Y.reshape(-1) != 255)
        take = np.sort(rng.choice(valid, size=min(n_roc, valid.size), replace=False))
        hw = store.Y.shape[1] * store.Y.shape[2]
        feats = []
        for pi in np.unique(take // hw):                           # only patches that contain sampled pixels
            F = np.moveaxis(build_inputs(store.X[pi:pi + 1], cfg["export"]["bands"], cfg["export"], chE), 1, -1).reshape(-1, len(chE))
            sel = take[(take // hw) == pi] - pi * hw
            feats.append(F[sel])
        p = rf.predict_proba(np.nan_to_num(np.concatenate(feats)))
        aucs, cv = roc_auc(store.Y.reshape(-1)[take], p)
        auc_rows.append({"method": "rf", "split": split, **{f"auc_{k}": v for k, v in aucs.items()}})
        out[("rf", split)] = cv
    return out


def _summary(df, auc, baseline_csv, thr):
    cols = ["iou_flood", "f1_flood", "precision_flood", "recall_flood", "bin_f1_flood", "iou_permanent", "miou", "overall_accuracy"]
    a = df[(df.stratum == "all") & (df.jrc_gt_threshold == thr)]
    a = a[["method", "split", "input_set", "seed", "n_train_aoi"] + cols]
    if baseline_csv.exists():
        b = pd.read_csv(baseline_csv)
        b = b[b.stratum == "all"][["method", "split"] + cols]
        a = pd.concat([b.assign(input_set="", seed="", n_train_aoi=""), a], ignore_index=True)
    return a.merge(auc[["method", "split", "auc_flood"]], on=["method", "split"], how="left") if "auc_flood" in auc else a


def _figures(df, results, runs_root, curves, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = df[(df.stratum == "all")]
    main = main[main.jrc_gt_threshold == main.jrc_gt_threshold.mode()[0]]   # main threshold (most rows)

    # loss curves
    hs = {n: pd.read_csv(runs_root / n / "history.csv") for n in results if (runs_root / n / "history.csv").exists()}
    if hs:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
        for n, h in hs.items():
            l, = ax[0].plot(h.epoch, h.train_loss, lw=1.2, label=n)
            ax[0].plot(h.epoch, h.val_loss, lw=1.2, ls="--", color=l.get_color())
            ax[1].plot(h.epoch, h.val_iou_flood, lw=1.2, color=l.get_color(), label=n)
        ax[0].set(xlabel="epoch", ylabel="loss (solid train, dashed val)"); ax[1].set(xlabel="epoch", ylabel="val IoU (flood)")
        ax[1].legend(frameon=False, fontsize=7)
        for a in ax: a.spines[["top", "right"]].set_visible(False)
        fig.savefig(fig_dir / "phase6_loss_curves.png", dpi=150); plt.close(fig)

    # ablation bars (seed 42, all AOIs)
    abl = main[(main.n_train_aoi == main.n_train_aoi.max()) & (main.seed == main.seed.min())]
    if len(abl):
        fig, a = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
        sets = sorted(abl.input_set.unique()); x = np.arange(len(sets))
        for j, (split, c) in enumerate([("val", "#6baed6"), ("test", "#08519c")]):
            v = [abl[(abl.input_set == s) & (abl.split == split)].iou_flood.mean() for s in sets]
            a.bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label=split)
        a.set_xticks(x, sets); a.set_xlabel("input set"); a.set_ylabel("IoU (flood)"); a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
        fig.savefig(fig_dir / "phase6_ablation.png", dpi=150); plt.close(fig)

    # learning curve
    lc = main[main.seed == main.seed.min()]
    lc = lc[lc.input_set.isin(lc[lc.n_train_aoi < lc.n_train_aoi.max()].input_set.unique())]
    if lc.n_train_aoi.nunique() > 1:
        fig, a = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
        for split, c in [("val", "#6baed6"), ("test", "#08519c")]:
            s = lc[lc.split == split].sort_values("n_train_aoi")
            a.plot(s.n_train_aoi, s.iou_flood, "o-", color=c, label=split)
        a.set_xlabel("number of training AOIs"); a.set_ylabel("IoU (flood)"); a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
        fig.savefig(fig_dir / "phase6_learning_curve.png", dpi=150); plt.close(fig)

    # ROC (flood class) per split
    for split in ("val", "test"):
        cv = {m: c for (m, s), c in curves.items() if s == split and "flood" in c}
        if cv:
            fig, a = plt.subplots(figsize=(4.4, 4.2), constrained_layout=True)
            for m, c in cv.items():
                a.plot(*c["flood"], lw=1.2, label=m)
            a.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
            a.set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC flood vs rest ({split})")
            a.legend(frameon=False, fontsize=7)
            fig.savefig(fig_dir / f"phase6_roc_flood_{split}.png", dpi=150); plt.close(fig)

    # confusion matrices of the best stage-1 run (by val flood IoU)
    s1 = main[(main.split == "val") & (main.n_train_aoi == main.n_train_aoi.max()) & (main.seed == main.seed.min())]
    if len(s1):
        best = s1.sort_values("iou_flood", ascending=False).method.iloc[0]
        for split in ("val", "test"):
            r = main[(main.method == best) & (main.split == split)]
            if not len(r):
                continue
            r = r.iloc[0]
            fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6), constrained_layout=True)
            for a, cm, labels, t in [(ax[0], np.array(r.cm3), CLASSES, "3 classes"),
                                     (ax[1], np.array(r.cm2), ("not flood", "flood"), "flood vs not")]:
                n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                a.imshow(n, cmap="Blues", vmin=0, vmax=1)
                for i in range(n.shape[0]):
                    for j in range(n.shape[1]):
                        a.text(j, i, f"{n[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center", fontsize=7,
                               color="white" if n[i, j] > 0.6 else "black")
                a.set_xticks(range(len(labels)), labels); a.set_yticks(range(len(labels)), labels)
                a.set_xlabel("predicted"); a.set_ylabel("reference"); a.set_title(t, fontsize=9)
            fig.suptitle(f"{best} - {split} (row-normalised)", fontsize=10)
            fig.savefig(fig_dir / f"phase6_confusion_{split}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
