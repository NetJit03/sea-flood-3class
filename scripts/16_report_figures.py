"""Report figures and tables after the v2 test (DESIGN row 52 e). CPU only; reads what is already on Drive.

  python scripts/16_report_figures.py            # writes outputs/report/{fig_*.png, tab_*.csv}

Nothing here changes a model, a threshold or a decision: every number comes from the saved joint histograms
(CV out-of-fold and test), history.csv files and the baseline result files. Missing inputs are skipped with
a note, so the script can be re-run as files arrive.

Figures                                         Tables
  fig_loss_curves_<model>.png  (10 folds)         tab_main_results.csv        CV and test, every model
  fig_confusion.png            (CV vs test)       tab_model_input_cv.csv      3 models x 2 input sets (CV)
  fig_roc_pr.png               (flood vs rest)    tab_variance_cv.csv         per-AOI F2 two-way decomposition
  fig_threshold_sensitivity.png (descriptive)     tab_per_aoi_test.csv        AOI, provider, F2 per model, area bias
  fig_reliability.png          (calibration)      tab_bootstrap_test.csv      AOI-cluster bootstrap CIs, paired diffs
  fig_per_aoi_test.png                            tab_subgroups_test.csv      Thailand/other, provider, urban/open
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
from src.eval.metrics import metrics_from_cm  # noqa: E402
from src.train.cv import N_BINS, cm_at_threshold, flood_scores, pick_threshold  # noqa: E402
from src.utils import load_config  # noqa: E402

CNN = {"unet": ("U-Net", ""), "dlv3p": ("DeepLabV3+", "_dlv3p")}
BASE_LABEL = {"rf_D_t": "RF D (CV thr.)", "rf_B_t": "RF B (CV thr.)", "rf_t": "RF E (CV thr.)", "rf_D": "RF D (argmax)",
              "rf_B": "RF B (argmax)", "rf": "RF E (argmax)", "otsu_global": "Otsu global", "change": "Change detection",
              "otsu_local": "Otsu local"}
COLORS = {"unet": "#0072B2", "dlv3p": "#E69F00", "rf_D_t": "#009E73", "otsu_global": "#7f7f7f", "change": "#CC79A7"}
SEEDS = [42, 1337, 2026, 2718, 3141]
BOOT = 2000


# ------------------------------------------------------------------ loading
def lock_threshold(runs: Path, tag: str, s: str = "D") -> float | None:
    p = runs / f"final_{s}{tag}_s42" / "LOCK.json"
    return json.loads(p.read_text())["threshold_flood"] if p.exists() else None


def cv_hists(runs: Path, s: str, tag: str):
    """Pooled out-of-fold histograms {'all': h, aoi: h} and per-fold history tables."""
    pooled, hist = {}, []
    for d in sorted(runs.glob(f"cv_{s}{tag}_s42_f*"), key=lambda p: int(p.name.rsplit("_f", 1)[1])):
        if not (d / "oof_hist.npz").exists():
            continue
        z = np.load(d / "oof_hist.npz")
        for k in z.files:
            key = "all" if k == "all" else k[5:]
            pooled[key] = pooled.get(key, 0) + z[k]
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv"); h["fold"] = int(d.name.rsplit("_f", 1)[1]); hist.append(h)
    return pooled, hist


def test_hists(outputs: Path, tag: str) -> dict:
    """{seed: {key: h}} from test_v2_D{tag}_hists.npz (keys s{seed}__{key})."""
    p = outputs / f"test_v2_D{tag}_hists.npz"
    if not p.exists():
        return {}
    z, out = np.load(p), {}
    for k in z.files:
        sd, key = k.split("__", 1)
        out.setdefault(int(sd[1:]), {})[key] = z[k]
    return out


def baseline_cms(outputs: Path, base_seed: int = 42) -> dict:
    """{method: {seed: {key: cm}}} from baselines_v2_test*.csv."""
    out = {}
    for s in SEEDS:
        f = outputs / f"baselines_v2_test{'' if s == base_seed else f'_s{s}'}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[d.seed == s] if "seed" in d else d
        for r in d.itertuples():
            out.setdefault(r.method, {}).setdefault(s, {})[r.key] = np.array(json.loads(r.cm))
    return out


def norm_key(k: str) -> str:
    return k.split("__", 1)[1] if "__" in k else k


# ------------------------------------------------------------------ metrics
def scores(cm) -> dict:
    s = flood_scores(np.asarray(cm))
    m = metrics_from_cm(np.asarray(cm))
    p = np.asarray(cm)
    bias = p[:, 2].sum() / p[2].sum() - 1 if p[2].sum() else np.nan
    return {"f2": s["f2"], "precision": s["precision"], "recall": s["recall"], "f1": s["f1"], "iou": s["iou"],
            "iou_permanent": m["iou_permanent"], "miou": m["miou"], "area_bias": bias}


def model_cms(cnn_h: dict, thr: dict, base: dict) -> dict:
    """{model: {seed: {key: cm}}} for the CNNs at their locked threshold plus every baseline."""
    out = {}
    for m, H in cnn_h.items():
        out[m] = {sd: {norm_key(k) if k.startswith(("aoi__", "prov__", "stratum__")) else k: cm_at_threshold(h, thr[m])
                       for k, h in d.items()} for sd, d in H.items()}
    for m, d in base.items():
        out[m] = {sd: {norm_key(k) if k != "all" else k: cm for k, cm in kk.items()} for sd, kk in d.items()}
    return out


def mean_sd(vals):
    v = np.asarray([x for x in vals if x == x], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan) if len(v) else (np.nan, np.nan)


# ------------------------------------------------------------------ ROC / PR / reliability from a histogram
def curves(h: np.ndarray):
    pos = h[2].sum(1).astype(float)                  # flood pixels per p_flood bin
    neg = (h[0] + h[1]).sum(1).astype(float)
    tp = np.cumsum(pos[::-1])[::-1]; fp = np.cumsum(neg[::-1])[::-1]   # predicted flood when p >= bin edge
    tpr, fpr = np.r_[tp / pos.sum(), 0.0], np.r_[fp / neg.sum(), 0.0]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.r_[tp / (tp + fp), 1.0]
    auc = float(np.trapezoid(tpr[::-1], fpr[::-1])) if hasattr(np, "trapezoid") else float(np.trapz(tpr[::-1], fpr[::-1]))
    rec = tpr
    ap = float(np.nansum((rec[:-1] - rec[1:]) * prec[:-1]))
    return fpr, tpr, rec, prec, auc, ap


def reliability(h: np.ndarray, n: int = 10):
    k = N_BINS // n
    cnt = h.sum((0, 2)).reshape(n, k).sum(1).astype(float)
    fl = h[2].sum(1).reshape(n, k).sum(1).astype(float)
    centers = (np.arange(N_BINS) + 0.5) / N_BINS
    meanp = (h.sum((0, 2)) * centers).reshape(n, k).sum(1) / np.maximum(cnt, 1)
    frac = fl / np.maximum(cnt, 1)
    ece = float(np.sum(cnt / cnt.sum() * np.abs(frac - meanp)))
    return meanp, frac, cnt, ece


# ------------------------------------------------------------------ bootstrap over AOIs
def boot_pooled(cms_by_seed: dict, aois: list, idx: np.ndarray) -> float:
    vals = []
    for d in cms_by_seed.values():
        cm = sum(d[aois[i]] for i in idx if aois[i] in d)
        vals.append(flood_scores(np.asarray(cm))["f2"])
    return float(np.mean(vals))


def boot_macro(cms_by_seed: dict, aois: list, idx: np.ndarray) -> float:
    return float(np.mean([np.mean([flood_scores(d[aois[i]])["f2"] for i in idx if aois[i] in d]) for d in cms_by_seed.values()]))


# ------------------------------------------------------------------ main
def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = drive or Path(cfg["project"]["drive_root"])
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    runs = drive / "outputs" / "runs_v2"
    rep = outputs / "report"; rep.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
    done = []

    thr = {m: lock_threshold(runs, tag) for m, (_, tag) in CNN.items()}
    cvh = {m: cv_hists(runs, "D", tag) for m, (_, tag) in CNN.items()}
    th = {m: test_hists(outputs, tag) for m, (_, tag) in CNN.items()}
    th = {m: v for m, v in th.items() if v}
    base = baseline_cms(outputs)
    for m in CNN:
        if thr[m] is None and cvh[m][0]:
            thr[m] = pick_threshold(cvh[m][0]["all"])

    # ---------- loss curves
    for m, (name, _) in CNN.items():
        hist = cvh[m][1]
        if not hist:
            continue
        fig, axs = plt.subplots(2, 5, figsize=(13, 5), sharex=False)
        for ax, h in zip(axs.flat, hist):
            ax.axvspan(-0.5, 7.5, color="0.93", lw=0)
            ax.plot(h.epoch, h.train_loss, color="#0072B2", label="train loss")
            if "val_loss" in h:
                ax.plot(h.epoch, h.val_loss, color="#D55E00", label="val loss")
            a2 = ax.twinx()
            if "val_f2" in h:
                a2.plot(h.epoch, h.val_f2, color="#009E73", ls="--", label="val F2 (best thr.)")
                b = int(h.val_f2.idxmax()); a2.axvline(h.epoch[b], color="0.4", lw=0.8, ls=":")
            a2.set_ylim(0, 1); a2.tick_params(labelsize=7)
            ax.set_title(f"fold {h.fold.iloc[0]}", fontsize=9); ax.tick_params(labelsize=7)
        for ax in axs.flat[len(hist):]:
            ax.axis("off")
        h1, l1 = axs.flat[0].get_legend_handles_labels()
        fig.legend(h1 + [plt.Line2D([], [], color="#009E73", ls="--")], l1 + ["val F2 (right axis)"], loc="lower center", ncol=3, frameon=False)
        fig.suptitle(f"{name} D, 10-fold CV: losses and validation F2 per epoch (grey = curriculum, dotted = best epoch)")
        fig.tight_layout(rect=(0, 0.05, 1, 0.96)); fig.savefig(rep / f"fig_loss_curves_{m}.png", dpi=300); plt.close(fig)
        done.append(f"fig_loss_curves_{m}.png")

    # ---------- confusion matrices (CV pooled OOF vs test, seeds summed)
    panels = []
    for m, (name, _) in CNN.items():
        if cvh[m][0]:
            panels.append((f"{name} D, CV (OOF)", cm_at_threshold(cvh[m][0]["all"], thr[m])))
        if m in th:
            panels.append((f"{name} D, test (5 seeds)", sum(cm_at_threshold(d["all"], thr[m]) for d in th[m].values())))
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.3))
        axs = np.atleast_1d(axs)
        lab = ["other", "permanent", "flood"]
        for ax, (title, cm) in zip(axs, panels):
            r = cm / cm.sum(1, keepdims=True)
            ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{r[i, j]:.2f}\n{cm[i, j] / 1e6:.2f}M", ha="center", va="center", fontsize=7,
                            color="white" if r[i, j] > 0.6 else "black")
            ax.set_xticks(range(3), lab, fontsize=7); ax.set_yticks(range(3), lab, fontsize=7)
            ax.set_xlabel("predicted"); ax.set_ylabel("label"); ax.set_title(title, fontsize=8)
        fig.suptitle("Confusion matrices, row-normalised (fraction and pixel count)", fontsize=9)
        fig.tight_layout(); fig.savefig(rep / "fig_confusion.png", dpi=300); plt.close(fig)
        done.append("fig_confusion.png")

    # ---------- ROC / PR, threshold sensitivity, reliability
    rf_h = {}
    p = outputs / "baselines_v2_test_rf_hists.npz"
    if p.exists():
        z = np.load(p)
        if "rf_D::all" in z.files:
            rf_h = {"rf_D_t": z["rf_D::all"]}
    rf_thr = {}
    p = outputs / "baselines_v2_rf_thresholds.json"
    if p.exists():
        rf_thr = json.loads(p.read_text())
    if any(cvh[m][0] for m in CNN) or th:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
        rows = []
        series = []
        for m, (name, _) in CNN.items():
            if cvh[m][0]:
                series.append((f"{name} D, CV", cvh[m][0]["all"], COLORS[m], "--", thr[m]))
            if m in th:
                series.append((f"{name} D, test", sum(d["all"] for d in th[m].values()), COLORS[m], "-", thr[m]))
        if rf_h:
            series.append(("RF D, test (seed 42)", rf_h["rf_D_t"], COLORS["rf_D_t"], "-", rf_thr.get("rf_D")))
        for lab_, h, c, ls, t in series:
            fpr, tpr, rec, prec, auc, apv = curves(h)
            a1.plot(fpr, tpr, color=c, ls=ls, label=f"{lab_} (AUC {auc:.3f})")
            a2.plot(rec, prec, color=c, ls=ls, label=f"{lab_} (AP {apv:.3f})")
            if t:
                cm = cm_at_threshold(h, t); s = flood_scores(cm)
                fp_rate = cm[:2, 2].sum() / cm[:2].sum()
                a1.plot(fp_rate, s["recall"], "o", color=c, ms=4); a2.plot(s["recall"], s["precision"], "o", color=c, ms=4)
            rows.append({"curve": lab_, "roc_auc": auc, "average_precision": apv})
        a1.plot([0, 1], [0, 1], color="0.7", lw=0.8)
        a1.set_xlabel("false positive rate (non-flood → flood)"); a1.set_ylabel("recall (true positive rate)")
        a2.set_xlabel("recall"); a2.set_ylabel("precision")
        a1.set_title("ROC, flood vs rest", fontsize=9); a2.set_title("Precision–recall, flood (dot = locked threshold)", fontsize=9)
        a1.legend(fontsize=6.5, frameon=False); a2.legend(fontsize=6.5, frameon=False)
        fig.tight_layout(); fig.savefig(rep / "fig_roc_pr.png", dpi=300); plt.close(fig)
        pd.DataFrame(rows).to_csv(rep / "tab_roc_pr.csv", index=False)
        done += ["fig_roc_pr.png", "tab_roc_pr.csv"]

        if th:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ts = np.arange(1, N_BINS) / N_BINS
            for m, (name, _) in CNN.items():
                if m not in th:
                    continue
                h = sum(d["all"] for d in th[m].values())
                sc = pd.DataFrame([flood_scores(cm_at_threshold(h, t)) for t in ts])
                ls = "-" if m == "unet" else "--"
                for col, c in (("f2", "#000000"), ("recall", "#0072B2"), ("precision", "#D55E00"), ("iou", "#009E73")):
                    ax.plot(ts, sc[col], color=c, ls=ls, lw=1.2, label=f"{col} ({name})")
                ax.axvline(thr[m], color="0.5", ls=ls, lw=0.8)
            ax.set_xlabel("flood probability threshold"); ax.set_ylabel("test score (pooled, 5 seeds)")
            ax.set_title("Threshold sensitivity on the test (descriptive; vertical = threshold locked from CV)", fontsize=8)
            ax.legend(fontsize=6, ncol=2, frameon=False); fig.tight_layout()
            fig.savefig(rep / "fig_threshold_sensitivity.png", dpi=300); plt.close(fig)
            done.append("fig_threshold_sensitivity.png")

        fig, ax = plt.subplots(figsize=(4.2, 4.2)); rows = []
        for lab_, h, c, ls, _ in series:
            mp, fr, cnt, ece = reliability(h)
            ax.plot(mp, fr, marker="o", ms=3, color=c, ls=ls, label=f"{lab_} (ECE {ece:.3f})")
            rows.append({"curve": lab_, "ece_10bins": ece})
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.8)
        ax.set_xlabel("mean predicted p(flood)"); ax.set_ylabel("observed flood fraction")
        ax.set_title("Reliability of p(flood)", fontsize=9); ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(rep / "fig_reliability.png", dpi=300); plt.close(fig)
        pd.DataFrame(rows).to_csv(rep / "tab_reliability.csv", index=False)
        done += ["fig_reliability.png", "tab_reliability.csv"]

    # ---------- main results table
    rows = []
    for s in ("B", "D"):
        for m, (name, tag) in CNN.items():
            pooled, _ = cvh[m] if s == "D" else cv_hists(runs, s, tag)
            if not pooled:
                continue
            t = thr[m] if s == "D" and thr[m] else pick_threshold(pooled["all"])
            rows.append({"model": f"{name} {s}", "data": "CV", "n_seeds": 1, "threshold": t,
                         **{f"{k}_mean": v for k, v in scores(cm_at_threshold(pooled["all"], t)).items()}})
    for m, (name, _) in CNN.items():
        if m in th:
            per = [scores(cm_at_threshold(d["all"], thr[m])) for d in th[m].values()]
            r = {"model": f"{name} D", "data": "test", "n_seeds": len(per), "threshold": thr[m]}
            for k in per[0]:
                r[f"{k}_mean"], r[f"{k}_sd"] = mean_sd([p[k] for p in per])
            rows.append(r)
    for kind in ("cv", "test"):
        f = outputs / f"baselines_v2_{kind}_seeds.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0)
            for meth, g in d.iterrows():
                rows.append({"model": BASE_LABEL.get(meth, meth), "data": kind.upper() if kind == "cv" else "test",
                             "n_seeds": g.n_seeds, **{c.replace("flood_", "").replace("_std", "_sd"): g[c] for c in d.columns
                                                            if c.startswith(("flood_", "miou"))}})
    if rows:
        pd.DataFrame(rows).to_csv(rep / "tab_main_results.csv", index=False); done.append("tab_main_results.csv")

    # ---------- 3 x 2 model x input (CV) and per-AOI two-way decomposition
    per_aoi, cells = {}, []
    for s in ("B", "D"):
        for m, (name, tag) in CNN.items():
            pooled, _ = cvh[m] if s == "D" else cv_hists(runs, s, tag)
            if not pooled:
                continue
            t = thr[m] if s == "D" and thr[m] else pick_threshold(pooled["all"])
            cells.append({"model": name, "input": s, **scores(cm_at_threshold(pooled["all"], t)), "threshold": t})
            per_aoi[(name, s)] = {k: flood_scores(cm_at_threshold(h, t))["f2"] for k, h in pooled.items() if k != "all"}
        rf_rows = []
        for sd in SEEDS:
            f = outputs / f"baselines_v2_cv{'' if sd == 42 else f'_s{sd}'}.csv"
            if f.exists():
                d = pd.read_csv(f); rf_rows.append(d[d.method == f"rf_{s}_t"])
        if rf_rows:
            d = pd.concat(rf_rows)
            a = d[d.key == "all"]
            cells.append({"model": "RF", "input": s, "f2": a.flood_f2.mean(), "iou": a.flood_iou.mean(),
                          "precision": a.flood_precision.mean(), "recall": a.flood_recall.mean(), "n_seeds": len(rf_rows)})
            g = d[d.key.str.startswith("aoi__")].groupby("key").flood_f2.mean()
            per_aoi[("RF", s)] = {k[5:]: v for k, v in g.items()}
    if cells:
        pd.DataFrame(cells).to_csv(rep / "tab_model_input_cv.csv", index=False); done.append("tab_model_input_cv.csv")
    if len(per_aoi) >= 4:
        df = pd.DataFrame(per_aoi).dropna()                  # rows AOI, cols (model, input): a balanced block design
        long = pd.DataFrame([{"aoi": a, "model": mo, "input": inp, "f2": df.loc[a, (mo, inp)]}
                             for a in df.index for (mo, inp) in df.columns])
        gm = long.f2.mean()
        ss = lambda col: float(long.groupby(col).f2.transform("mean").sub(gm).pow(2).sum())  # noqa: E731
        ss_tot = float(((long.f2 - gm) ** 2).sum())
        ss_aoi, ss_mod, ss_inp = ss("aoi"), ss("model"), ss("input")
        cellm = long.groupby(["model", "input"]).f2.transform("mean")
        ss_int = float(((cellm - gm) ** 2).sum()) - ss_mod - ss_inp
        ss_res = ss_tot - ss_aoi - ss_mod - ss_inp - ss_int
        pd.DataFrame([{"source": k, "sum_sq": v, "share": v / ss_tot} for k, v in
                      (("AOI", ss_aoi), ("model", ss_mod), ("input", ss_inp), ("model x input", ss_int),
                       ("residual (AOI x model/input)", ss_res), ("total", ss_tot))]).to_csv(rep / "tab_variance_cv.csv", index=False)
        df.round(4).to_csv(rep / "tab_per_aoi_cv_model_input.csv")
        done += ["tab_variance_cv.csv", "tab_per_aoi_cv_model_input.csv"]

    # ---------- test: per AOI, bootstrap, subgroups
    allcm = model_cms({m: th[m] for m in th}, thr, base)
    if allcm:
        man_p = outputs / "phase2_v2test_manifest.csv"
        prov = (pd.read_csv(man_p, dtype=str).drop_duplicates("aoi_id").set_index("aoi_id").label_quality.str.replace("analyst_", "")
                if man_p.exists() else pd.Series(dtype=str))
        aois = sorted({k for d in next(iter(allcm.values())).values() for k in d
                       if k not in ("all",) and not k.startswith(("analyst", "urban", "open")) and k[:2].isupper() and "_" in k})
        show = [m for m in ("unet", "dlv3p", "rf_D_t", "rf_B_t", "otsu_global", "change", "otsu_local") if m in allcm]
        label = lambda m: CNN[m][0] + " D" if m in CNN else BASE_LABEL.get(m, m)  # noqa: E731
        rows = []
        for a in aois:
            r = {"aoi": a, "country": a[:2], "provider": prov.get(a, "")}
            for m in show:
                per = [scores(d[a]) for d in allcm[m].values() if a in d]
                r[f"{label(m)} F2"], r[f"{label(m)} F2 sd"] = mean_sd([p["f2"] for p in per])
                if m in CNN:
                    r[f"{label(m)} area_bias"] = mean_sd([p["area_bias"] for p in per])[0]
                    r["flood_px"] = int(next(iter(allcm[m].values()))[a][2].sum())
            rows.append(r)
        pa = pd.DataFrame(rows).sort_values(f"{label(show[0])} F2", ascending=False)
        pa.to_csv(rep / "tab_per_aoi_test.csv", index=False); done.append("tab_per_aoi_test.csv")

        rng = np.random.default_rng(42)
        idxs = [rng.integers(0, len(aois), len(aois)) for _ in range(args.boot)]
        full = np.arange(len(aois))
        brow, bdist = [], {}
        for m in show:
            pt, mac = boot_pooled(allcm[m], aois, full), boot_macro(allcm[m], aois, full)
            bp = np.array([boot_pooled(allcm[m], aois, i) for i in idxs])
            bm = np.array([boot_macro(allcm[m], aois, i) for i in idxs])
            bdist[m] = bp
            brow.append({"model": label(m), "n_seeds": len(allcm[m]), "pooled_f2": pt, "pooled_ci_lo": np.percentile(bp, 2.5),
                         "pooled_ci_hi": np.percentile(bp, 97.5), "macro_f2": mac, "macro_ci_lo": np.percentile(bm, 2.5),
                         "macro_ci_hi": np.percentile(bm, 97.5)})
        if "unet" in bdist:
            for m in show:
                if m == "unet":
                    continue
                dlt = bdist["unet"] - bdist[m]
                brow.append({"model": f"U-Net D − {label(m)}", "pooled_f2": boot_pooled(allcm["unet"], aois, full) - boot_pooled(allcm[m], aois, full),
                             "pooled_ci_lo": np.percentile(dlt, 2.5), "pooled_ci_hi": np.percentile(dlt, 97.5),
                             "share_boot_unet_better": float((dlt > 0).mean())})
        pd.DataFrame(brow).to_csv(rep / "tab_bootstrap_test.csv", index=False); done.append("tab_bootstrap_test.csv")

        rows = []
        groups = {"Thailand": [a for a in aois if a.startswith("TH")], "other countries": [a for a in aois if not a.startswith("TH")]}
        for m in show:
            for gname, members in groups.items():
                per = [scores(sum(d[a] for a in members if a in d)) for d in allcm[m].values()]
                rows.append({"model": label(m), "group": gname, **{k: mean_sd([p[k] for p in per])[0] for k in per[0]}})
            keys = sorted({k for d in allcm[m].values() for k in d if k.startswith("analyst") or k in ("urban", "open")})
            for k in keys:
                per = [scores(d[k]) for d in allcm[m].values() if k in d]
                rows.append({"model": label(m), "group": k.replace("analyst_", "provider "), **{kk: mean_sd([p[kk] for p in per])[0] for kk in per[0]}})
        pd.DataFrame(rows).to_csv(rep / "tab_subgroups_test.csv", index=False); done.append("tab_subgroups_test.csv")

        fig, ax = plt.subplots(figsize=(7.5, 5))
        order = pa.aoi.tolist()[::-1]
        w = 0.8 / len([m for m in ("unet", "dlv3p", "rf_D_t", "otsu_global") if m in show])
        for j, m in enumerate([m for m in ("unet", "dlv3p", "rf_D_t", "otsu_global") if m in show]):
            v = pa.set_index("aoi").loc[order]
            ax.barh(np.arange(len(order)) + 0.4 - w / 2 - j * w, v[f"{label(m)} F2"], height=w, color=COLORS[m],
                    xerr=v[f"{label(m)} F2 sd"].fillna(0), error_kw={"lw": 0.6}, label=label(m))
        ax.set_yticks(range(len(order)), [f"{a} ({prov.get(a, '')})" for a in order], fontsize=7)
        ax.set_xlabel("flood F2 on the test (mean ± SD over seeds)"); ax.set_xlim(0, 1)
        ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.set_title("Test F2 per AOI (label provider in brackets)", fontsize=9)
        fig.tight_layout(); fig.savefig(rep / "fig_per_aoi_test.png", dpi=300); plt.close(fig)
        done.append("fig_per_aoi_test.png")

    print(f"wrote {len(done)} files to {rep}:")
    for f in done:
        print("  ", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
