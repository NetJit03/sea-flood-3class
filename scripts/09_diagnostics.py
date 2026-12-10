"""Phase 8: diagnostics - WHY is flood IoU low? (decides what a v2 may change; no new training).

Three questions, answered separately so they can be quoted in the Discussion:

1. Model fit on TRAIN (and VAL) - is it under-fitting (train IoU also low) or failing to transfer
   (train high, val/test low)?  Per run: flood IoU / precision / recall, true vs predicted flood
   fraction, per AOI and per land-cover group.  Model predictions are made for TRAIN and VAL only;
   the test set is NOT predicted again here (its metrics are already in outputs/eval).
2. Label-SAR agreement (no model) - does the reference flood label show a water signature in the
   Sentinel-1 pair we use?  For every labelled pixel:
       dark      post_VV < t_water   (t_water = train-tuned change-detection threshold, baselines params.json)
       darkened  post_VV - pre_VV < t_darken  (default -3 dB)
       brighter  post_VV - pre_VV > t_bright  (default +3 dB; double bounce: flooded vegetation / built-up)
   reported per split x AOI x WorldCover group x reference class.  A large share of flood-labelled
   pixels that are neither dark nor darkened is flood that this SAR pair cannot see (label from
   another date/sensor, flood under canopy or in towns, receded water) - a ceiling for ANY model.
3. Pixel-rule ceiling (oracle) - the best change-detection rule (t_diff, t_water) tuned on each AOI's
   OWN labels, and the AUC of -diff_VV / -post_VV for flood vs other land.  An oracle can only be
   optimistic, so a low oracle IoU means the pixel signal itself is weak for that AOI.

Splits: TRAIN and VAL by default.  --include-test adds TEST to parts 2-3 (label/SAR description only,
no model) - use those rows to EXPLAIN the v1 test result, never to choose a v2 setting.

Outputs (outputs/diagnostics/): model_fit.csv, label_sar_agreement.csv, oracle_rules.csv,
         feature_quantiles.csv; figures <drive>/outputs/figures/phase8_label_sar.png, phase8_diffvv_hist.png
Usage:   python scripts/09_diagnostics.py [--runs unet_B_s42_aoiall unet_D_s42_aoiall] [--include-test] [--no-model]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import decode  # noqa: E402
from src.eval.metrics import StrataAccumulator  # noqa: E402
from src.utils import load_config  # noqa: E402

# ESA WorldCover v200 classes -> groups that matter for SAR flood visibility
LC = {"tree/mangrove": (10, 95), "cropland": (40,), "grass/shrub/wetland": (20, 30, 90),
      "built-up": (50,), "open water": (80,)}
LC_NAMES = list(LC) + ["other"]
NG = len(LC_NAMES)
FLAGS = ["n", "dark", "darkened", "brighter", "dark_and_darkened", "dark_or_darkened", "no_dry_pre"]
TD_GRID = (99, 2, 1, 0, -0.5, -1, -1.5, -2, -3, -4, -5, -6, -8, -10)     # 99 = post-only rule
TW_GRID = (-8, -10, -11, -12, -13, -14, -15, -16, -18, -20, -22)
CLS = {0: "other", 1: "permanent", 2: "flood"}


def lc_group(wc: np.ndarray) -> np.ndarray:
    g = np.full(wc.shape, NG - 1, np.int8)
    for i, codes in enumerate(LC.values()):
        g[np.isin(wc, codes)] = i
    return g


def load_split(root: Path, split: str):
    for f in sorted((root / split).glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        yield z["X"], z["Y"], json.loads(str(z["meta"]))


def find_params(cfg) -> dict:
    for p in (ROOT / cfg["paths"]["outputs"] / "baselines" / "params.json",
              Path(cfg["project"]["drive_root"]) / "outputs" / "baselines" / "params.json"):
        if p.exists():
            return json.loads(p.read_text())
    return {}


# ---------------------------------------------------------------- part 2 + sample for part 3
def scan_split(root, split, cfg, t_water, t_darken, t_bright, n_sample, rng):
    """Exact per-pixel counts (per AOI) and a class-stratified, weighted pixel sample."""
    ex, bands = cfg["export"], cfg["export"]["bands"]
    counts, samples = {}, []
    for X, Y, meta in load_split(root, split):
        d = decode(X, bands, ex)
        post, diff = d["post_VV"], d["diff_VV"]
        valid = (Y != 255) & np.isfinite(post) & np.isfinite(diff)
        v = valid.reshape(-1)
        y = Y.reshape(-1)[v].astype(np.int64)
        g = lc_group(d["worldcover"]).reshape(-1)[v]
        p, df = post.reshape(-1)[v], diff.reshape(-1)[v]
        dark, darkened, bright = p < t_water, df < t_darken, df > t_bright
        nodry = d["n_pre_dry"].reshape(-1)[v] == 0
        fl = np.stack([np.ones_like(dark), dark, darkened, bright, dark & darkened, dark | darkened, nodry], 1)
        code = y * NG + g
        c = np.stack([np.bincount(code, weights=fl[:, j], minlength=3 * NG) for j in range(fl.shape[1])], 1)
        key = meta["aoi_id"]
        counts[key] = counts.get(key, 0) + c
        extra = {n: d[n].reshape(-1)[v] for n in ("post_VH", "hand", "dem", "jrc_occurrence")}
        for k in (0, 1, 2):                                       # weighted sample: weight = pixels / sampled
            idx = np.flatnonzero(y == k)
            if not idx.size:
                continue
            take = rng.choice(idx, size=min(n_sample, idx.size), replace=False)
            samples.append(pd.DataFrame({
                "split": split, "aoi": key, "y": k, "lc": g[take], "w": idx.size / take.size,
                "post_VV": p[take], "diff_VV": df[take], **{n: a[take] for n, a in extra.items()}}))
    return counts, (pd.concat(samples, ignore_index=True) if samples else pd.DataFrame())


def agreement_rows(split, counts) -> list[dict]:
    rows = []
    per = dict(counts)
    per["ALL"] = sum(counts.values())
    for aoi, c in per.items():
        c = c.reshape(3, NG, len(FLAGS))
        for k in (0, 1, 2):
            for gi, gname in list(enumerate(LC_NAMES)) + [(None, "all")]:
                v = c[k].sum(0) if gi is None else c[k, gi]
                if v[0] == 0:
                    continue
                r = {"split": split, "aoi": aoi, "landcover": gname, "label_class": CLS[k], "n": int(v[0])}
                r.update({f"frac_{f}": v[j] / v[0] for j, f in enumerate(FLAGS) if j})
                rows.append(r)
    return rows


# ---------------------------------------------------------------- part 3
def w_iou(pred, t, w) -> float:
    tp = w[pred & t].sum(); fp = w[pred & ~t].sum(); fn = w[~pred & t].sum()
    return float(tp / (tp + fp + fn)) if tp + fp + fn > 0 else float("nan")


def oracle_rows(sample: pd.DataFrame, thr_jrc: float, params: dict) -> list[dict]:
    from sklearn.metrics import roc_auc_score
    rows = []
    groups = [((s, a), g) for (s, a), g in sample.groupby(["split", "aoi"])]
    groups += [((s, "ALL"), g) for s, g in sample.groupby("split")]
    for (split, aoi), g in groups:
        t = (g.y == 2).to_numpy(); w = g.w.to_numpy()
        diff, post = g.diff_VV.to_numpy(), g.post_VV.to_numpy()
        notperm = g.jrc_occurrence.to_numpy() < thr_jrc
        best = (-1.0, None)
        for td in TD_GRID:
            m = (diff < td) & notperm
            for tw in TW_GRID:
                iou = w_iou(m & (post < tw), t, w)
                if np.nan_to_num(iou) > best[0]:
                    best = (iou, (td, tw))
        r = {"split": split, "aoi": aoi, "n_flood_px": float(w[t].sum()), "flood_frac": float(w[t].sum() / w.sum()),
             "oracle_iou": best[0], "oracle_t_diff_db": best[1][0] if best[1] else np.nan,
             "oracle_t_water_db": best[1][1] if best[1] else np.nan}
        if "change_t_diff_db" in params:                           # the train-tuned rule (= baseline 'change')
            r["train_rule_iou"] = w_iou((diff < params["change_t_diff_db"]) & (post < params["change_t_water_db"]) & notperm, t, w)
        land = (g.y != 1).to_numpy()                               # flood vs other land (permanent left out)
        if t[land].any() and (~t[land]).any():
            r["auc_minus_diffVV"] = float(roc_auc_score(t[land], -diff[land], sample_weight=w[land]))
            r["auc_minus_postVV"] = float(roc_auc_score(t[land], -post[land], sample_weight=w[land]))
        rows.append(r)
    return rows


def w_quantiles(v, w, qs):
    o = np.argsort(v); v, w = v[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, v)


def quantile_rows(sample: pd.DataFrame) -> list[dict]:
    rows = []
    for (split, k), g in sample.groupby(["split", "y"]):
        for f in ("post_VV", "post_VH", "diff_VV", "hand", "dem"):
            q = w_quantiles(g[f].to_numpy(np.float64), g.w.to_numpy(), [0.1, 0.5, 0.9])
            rows.append({"split": split, "label_class": CLS[k], "feature": f, "p10": q[0], "p50": q[1], "p90": q[2]})
    return rows


# ---------------------------------------------------------------- part 1
def model_fit_rows(cfg, runs, splits, patches_root, ckpt_root, stats) -> list[dict]:
    import torch
    from src.data.dataset import PatchDataset, PatchStore
    spec = importlib.util.spec_from_file_location("tr", ROOT / "scripts" / "06_train_unet.py")
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bands, ex = cfg["export"]["bands"], cfg["export"]
    rows = []
    for split in splits:
        store = PatchStore(patches_root, split)
        lcg = lc_group(store.X[:, bands.index("worldcover")])
        for run in runs:
            ck_path = ckpt_root / run / "best.pt"
            if not ck_path.exists():
                print(f"[skip] {run}: no {ck_path}"); continue
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            model = tr.build_model(cfg, len(ck["channels"]), pretrained=False).to(device)
            model.load_state_dict(ck["model"]); model.eval()
            dl = torch.utils.data.DataLoader(PatchDataset(store, bands, ex, ck["channels"], stats, None),
                                             batch_size=16, shuffle=False, num_workers=2)
            preds = []
            with torch.no_grad():
                for x, _ in dl:
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        preds.append(model(x.to(device)).argmax(1).cpu().numpy().astype(np.uint8))
            pred = np.concatenate(preds)
            acc = StrataAccumulator()
            for i in range(len(store)):
                acc.update(store.Y[i:i + 1], pred[i:i + 1], tags={"aoi": store.meta[i]["aoi_id"]},
                           strata={"landcover": {n: lcg[i:i + 1] == k for k, n in enumerate(LC_NAMES)}})
            for r in acc.table():
                cm = np.array(r["cm3"])
                if cm.sum() == 0:
                    continue
                rows.append({"run": run, "split": split, "stratum": r["stratum"], "value": r["value"],
                             "iou_flood": r["iou_flood"], "precision_flood": r["precision_flood"],
                             "recall_flood": r["recall_flood"], "iou_permanent": r["iou_permanent"],
                             "true_flood_frac": cm[2].sum() / cm.sum(), "pred_flood_frac": cm[:, 2].sum() / cm.sum(),
                             "n_pixels": int(cm.sum())})
            a = [x for x in rows if x["run"] == run and x["split"] == split and x["stratum"] == "all"][0]
            print(f"{run:24s} {split:5s} IoU_flood {a['iou_flood']:.3f}  P {a['precision_flood']:.3f}  "
                  f"R {a['recall_flood']:.3f}  flood frac true {a['true_flood_frac']:.3f} pred {a['pred_flood_frac']:.3f}")
            del model
        del store
    return rows


# ---------------------------------------------------------------- figures
def figures(agree: pd.DataFrame, sample: pd.DataFrame, fig_dir: Path, t_water, t_darken):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fl = agree[(agree.label_class == "flood") & (agree.landcover == "all")].copy()
    fl["_o"] = fl.split.map({"train": 0, "val": 1, "test": 2})
    fl = fl.sort_values(["_o", "aoi"])
    parts = [("dark & darkened", fl.frac_dark_and_darkened, "#08519c"),
             ("dark only", fl.frac_dark - fl.frac_dark_and_darkened, "#6baed6"),
             ("darkened only", fl.frac_darkened - fl.frac_dark_and_darkened, "#c6dbef"),
             ("no water signal", 1 - fl.frac_dark_or_darkened, "#d9d9d9")]
    lcf = agree[(agree.label_class == "flood") & (agree.aoi == "ALL") & (agree.landcover != "all")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.32 * len(fl) + 2.2), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.2, 1]})
    yl = [f"{s} | {a}" for s, a in zip(fl.split, fl.aoi)]
    left = np.zeros(len(fl))
    for lab, v, c in parts:
        ax[0].barh(range(len(fl)), v.to_numpy(), left=left, color=c, label=lab); left += v.to_numpy()
    ax[0].set_yticks(range(len(fl)), yl, fontsize=8); ax[0].invert_yaxis(); ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("share of flood-labelled pixels")
    ax[0].set_title(f"SAR signature of reference flood (dark: post VV < {t_water:g} dB; darkened: change < {t_darken:g} dB)", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.06))
    present = [n for n in LC_NAMES if n in set(lcf.landcover)]
    sp = [s for s in ("train", "val", "test") if s in set(lcf.split)]
    wbar = 0.8 / max(len(sp), 1)
    for s_i, split in enumerate(sp):
        g = lcf[lcf.split == split].set_index("landcover").reindex(present)
        x = np.arange(len(present)) - 0.4 + wbar * (s_i + 0.5)
        ax[1].bar(x, (1 - g.frac_dark_or_darkened).fillna(0), wbar, label=f"{split} (n={int(g.n.sum()):,})")
    ax[1].set_xticks(np.arange(len(present)), present, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("share of flood pixels with NO water signal"); ax[1].set_ylim(0, 1)
    ax[1].set_title("by WorldCover group", fontsize=9); ax[1].legend(frameon=False, fontsize=7)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.savefig(fig_dir / "phase8_label_sar.png", dpi=150); plt.close(fig)

    splits = [s for s in ("train", "val", "test") if s in set(sample.split)]
    fig, ax = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 3.2), sharey=True, constrained_layout=True, squeeze=False)
    bins = np.linspace(-20, 12, 81)
    for a, s in zip(ax[0], splits):
        for k, c in ((0, "#969696"), (2, "#08519c")):
            g = sample[(sample.split == s) & (sample.y == k)]
            if len(g):
                a.hist(g.diff_VV.clip(bins[0], bins[-1]), bins=bins, weights=g.w, density=True, histtype="step", lw=1.4, color=c, label=CLS[k])
        a.axvline(t_darken, color="#de2d26", lw=0.8, ls="--")
        a.set(title=s, xlabel="post - pre VV (dB)"); a.spines[["top", "right"]].set_visible(False)
    ax[0][0].set_ylabel("density (pixel-weighted)"); ax[0][0].legend(frameon=False)
    fig.savefig(fig_dir / "phase8_diffvv_hist.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None, patches_root=None, ckpt_root=None, out_dir=None, fig_dir=None, stats_path=None, params=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["unet_B_s42_aoiall", "unet_D_s42_aoiall"])
    ap.add_argument("--no-model", action="store_true", help="skip part 1 (no GPU needed)")
    ap.add_argument("--include-test", action="store_true", help="add TEST to the label/SAR description (no model)")
    ap.add_argument("--t-darken", type=float, default=-3.0)
    ap.add_argument("--t-bright", type=float, default=3.0)
    ap.add_argument("--t-water", type=float, default=None, help="default: train-tuned change_t_water_db, else -15")
    ap.add_argument("--n-sample", type=int, default=4000, help="sampled pixels per class per window (part 3)")
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = Path(cfg["project"]["drive_root"])
    patches_root = patches_root or drive / "data" / "patches"
    ckpt_root = ckpt_root or drive / "checkpoints"
    out_dir = out_dir or ROOT / cfg["paths"]["outputs"] / "diagnostics"
    fig_dir = fig_dir or drive / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    params = find_params(cfg) if params is None else params
    t_water = args.t_water if args.t_water is not None else float(params.get("change_t_water_db", -15.0))
    thr_jrc = cfg["label"]["permanent_water"]["threshold_pct"]
    splits = ["train", "val"] + (["test"] if args.include_test else [])
    rng = np.random.default_rng(0)
    print(f"thresholds: dark post_VV < {t_water} dB | darkened < {args.t_darken} dB | brighter > {args.t_bright} dB")

    if not args.no_model:
        stats_file = stats_path
        if stats_file is None:
            for p in (ROOT / cfg["paths"]["outputs"] / "norm_stats.json", drive / "outputs" / "norm_stats.json"):
                if p.exists():
                    stats_file = p; break
        if stats_file is None:
            raise FileNotFoundError("norm_stats.json not found (run the session cell that copies outputs from Drive)")
        stats = json.loads(Path(stats_file).read_text())
        pd.DataFrame(model_fit_rows(cfg, args.runs, ["train", "val"], patches_root, ckpt_root, stats)).to_csv(out_dir / "model_fit.csv", index=False)

    agree, samples = [], []
    for split in splits:
        if not (patches_root / split).exists():
            continue
        counts, sample = scan_split(patches_root, split, cfg, t_water, args.t_darken, args.t_bright, args.n_sample, rng)
        agree += agreement_rows(split, counts); samples.append(sample)
    agree = pd.DataFrame(agree); sample = pd.concat(samples, ignore_index=True)
    agree.to_csv(out_dir / "label_sar_agreement.csv", index=False)
    orc = pd.DataFrame(oracle_rows(sample, thr_jrc, params))
    orc.to_csv(out_dir / "oracle_rules.csv", index=False)
    pd.DataFrame(quantile_rows(sample)).to_csv(out_dir / "feature_quantiles.csv", index=False)
    figures(agree, sample, fig_dir, t_water, args.t_darken)

    fl = agree[(agree.label_class == "flood") & (agree.landcover == "all")][
        ["split", "aoi", "n", "frac_dark_and_darkened", "frac_dark_or_darkened", "frac_brighter", "frac_no_dry_pre"]]
    show = fl.merge(orc[["split", "aoi", "oracle_iou", "train_rule_iou", "auc_minus_diffVV"] if "train_rule_iou" in orc
                        else ["split", "aoi", "oracle_iou", "auc_minus_diffVV"]], on=["split", "aoi"], how="left")
    print("\nFlood-labelled pixels: SAR water signature and pixel-rule ceiling")
    print(show.round(3).to_string(index=False))
    print(f"\nSaved {out_dir}/[model_fit, label_sar_agreement, oracle_rules, feature_quantiles].csv; "
          f"figures {fig_dir}/phase8_label_sar.png, phase8_diffvv_hist.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
