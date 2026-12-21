"""Explainability and error analysis on the v2 test (post-hoc and descriptive; nothing feeds back into a model).

  python scripts/17_xai.py                  # GPU recommended (~30-60 min); writes outputs/report/xai/
  python scripts/17_xai.py --rf             # also Random Forest D: permutation importance + TreeSHAP (CPU, +1-1.5 h;
                                            # needs `pip install shap`)

1. Grouped permutation importance (global; Hoehl et al. 2024; Brenning 2023 for correlated inputs).
   Groups are DATA SOURCES, permuted at the raw-band level so that derived channels follow:
   post (post_VV, post_VH) | pre (pre_VV, pre_VH) | terrain (dem, hand, slope). diff_* is recomputed from the
   permuted bands, so 'post' and 'pre' each remove that image's information wherever the network uses it.
   A band group is swapped between patches (whole-patch permutation keeps realistic spatial structure).
   Score = drop in pooled flood F2 / IoU at the locked threshold, for every final seed (U-Net D, DeepLabV3+ D).
2. Case patches (local): one patch per error type, picked from the U-Net seed-42 errors:
   missed flood (Cotabato, Cagayan), false alarm (Chachoengsao, BKK_EAST, Hue mountains), good (Nghean).
   - Occlusion: 32x32 window, stride 16, all channels set to the training mean (0 after z-scoring).
   - Integrated Gradients with SmoothGrad (baseline 0, 32 steps, 8 noisy copies, sigma 0.15).
   Target = mean p(flood) over label-flood OR predicted-flood pixels of the patch.
   - Sanity (model randomisation): Spearman correlation of the IG map of the trained vs a randomly
     initialised network; a faithful map should not survive randomisation (low correlation).
   - Deletion (functional metric): remove the top-k% pixels of each map (set to 0) and track the target;
     lower area under the curve = more faithful; compared with a random order.
   Channel-group shares of |IG| inside the target mask are reported per case.
3. Random Forest D (--rf; seed 42, refitted on the pool exactly as the locked test model: same pixel sample, seed and
   settings, checked against baselines_v2_test.csv). The RF has no gradients and works pixel by pixel, so:
   - global: the same grouped permutation importance as the CNNs (same permutations);
   - local/global attribution: TreeSHAP (Lundberg et al. 2020, Nat. Mach. Intell. 2:56-67), exact Shapley values of
     p(flood) for each of the 9 features; the additivity check (sum of SHAP + base value = p(flood)) replaces the
     randomisation and deletion checks needed for approximate gradient maps. Global = mean |SHAP| on a class-stratified
     sample of test pixels; local = SHAP maps on a coarse grid of the same case patches (TreeSHAP costs ~0.1-0.5 s per
     pixel for 100 deep trees). Gini importances are not used (biased; Strobl et al. 2007, BMC Bioinformatics 8:25).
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
from src.data.features import channels_from_decoded, decode  # noqa: E402
from src.train.cv import cm_at_threshold, flood_scores, joint_hist  # noqa: E402
from src.utils import load_config  # noqa: E402

GROUPS = {"post": ["post_VV", "post_VH"], "pre": ["pre_VV", "pre_VH"], "terrain": ["dem", "hand", "slope"]}
CH_GROUP = {"post_VV": "post", "post_VH": "post", "pre_VV": "pre", "pre_VH": "pre", "diff_VV": "diff",
            "diff_VH": "diff", "dem": "terrain", "hand": "terrain", "slope": "terrain", "jrc_occurrence": "jrc"}
CASES = [("PH_2026_COTABATO", "fn", "missed flood"), ("PH_2025_CAGAYAN", "fn", "missed flood"),
         ("TH_2026_CHACHOENGSAO", "fp", "false alarm"), ("TH_2026_BKK_EAST", "fp", "false alarm"),
         ("VN_2025_HUE", "fp", "mountains"), ("VN_2025_NGHEAN", "tp", "good")]
SEEDS = [42, 1337, 2026, 2718, 3141]


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Runner:
    """Loads one locked final model and runs batched inference on z-scored inputs."""

    def __init__(self, cv, cfg, lock, device):
        import torch
        self.torch = torch
        c = json.loads(json.dumps(cfg)); c["train"]["model"] = lock.get("arch", "unet")
        ck = torch.load(lock["checkpoint"], map_location=device, weights_only=False)
        self.channels = ck["channels"]
        self.stats = json.loads((Path(lock["_run_dir"]) / "norm_stats.json").read_text())
        self.model = cv.build_model(c, len(self.channels), pretrained=False).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.thr, self.device, self.cfg, self.cv, self.c = lock["threshold_flood"], device, cfg, cv, c

    def inputs(self, xraw):
        return channels_from_decoded(decode(xraw, self.cfg["export"]["bands"], self.cfg["export"]), self.channels, self.stats)

    def proba(self, xin, batch=16):
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(xin), batch):
                x = torch.from_numpy(np.ascontiguousarray(xin[i:i + batch])).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                    out.append(self.model(x).float().softmax(1).cpu().numpy())
        return np.concatenate(out)


def pooled_scores(runner, X, Y, perm=None, band_idx=None, batch=16):
    """Pooled flood F2/IoU over all patches; optional whole-patch permutation of raw bands `band_idx`."""
    h = 0
    for i in range(0, len(X), batch):
        xr = X[i:i + batch].copy()
        if perm is not None:
            xr[:, band_idx] = X[perm[i:i + batch]][:, band_idx]
        p = runner.proba(runner.inputs(xr), batch)
        h = h + joint_hist(p, Y[i:i + batch])
    s = flood_scores(cm_at_threshold(h, runner.thr))
    return {"f2": s["f2"], "iou": s["iou"], "recall": s["recall"], "precision": s["precision"]}


def rf_pooled_scores(rf, chX, cfg, Xp, Y, thr, batch=16):
    """Pooled flood F2/IoU of a fitted RF on raw patches Xp at threshold thr (p(flood) >= thr)."""
    from src.data.features import build_inputs
    h = 0
    for i in range(0, len(Xp), batch):
        xb = Xp[i:i + batch]
        F = np.moveaxis(build_inputs(xb, cfg["export"]["bands"], cfg["export"], chX), 1, -1).reshape(-1, len(chX))
        pr = np.zeros((F.shape[0], 3), np.float32)
        pr[:, rf.classes_.astype(int)] = rf.predict_proba(np.nan_to_num(F))
        pr = np.moveaxis(pr.reshape(len(xb), *xb.shape[-2:], 3), -1, 1)
        h = h + joint_hist(pr, Y[i:i + batch])
    s = flood_scores(cm_at_threshold(h, thr))
    return {"f2": s["f2"], "iou": s["iou"], "recall": s["recall"], "precision": s["precision"]}


def target_fn(torch, model, mask):
    m = torch.from_numpy(mask.astype(np.float32))

    def f(x):
        p = model(x).float().softmax(1)[:, 2]
        mm = m.to(p.device)
        return (p * mm).sum((1, 2)) / mm.sum().clamp(min=1)
    return f


def occlusion(torch, f, x, win=32, stride=16, batch=32):
    H = x.shape[-1]
    with torch.no_grad():
        base = float(f(torch.from_numpy(x[None]).to(DEV)).item())
    pos = [(r, c) for r in range(0, H - win + 1, stride) for c in range(0, H - win + 1, stride)]
    heat, cnt = np.zeros((H, H)), np.zeros((H, H))
    with torch.no_grad():
        for i in range(0, len(pos), batch):
            xs = np.repeat(x[None], len(pos[i:i + batch]), 0)
            for k, (r, c) in enumerate(pos[i:i + batch]):
                xs[k, :, r:r + win, c:c + win] = 0
            v = f(torch.from_numpy(xs).to(DEV)).cpu().numpy()
            for k, (r, c) in enumerate(pos[i:i + batch]):
                heat[r:r + win, c:c + win] += base - v[k]; cnt[r:r + win, c:c + win] += 1
    return heat / np.maximum(cnt, 1), base


def integrated_gradients(torch, f, x, steps=32, n_noise=8, sigma=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    xt = torch.from_numpy(x[None])
    total = torch.zeros_like(xt)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for _ in range(n_noise):
        xn = xt + sigma * torch.randn(xt.shape, generator=g)
        grads = torch.zeros_like(xt)
        for i in range(0, steps, 8):
            a = alphas[i:i + 8].view(-1, 1, 1, 1)
            xi = (a * xn).to(DEV).requires_grad_(True)
            f(xi).sum().backward()
            grads += xi.grad.detach().cpu().sum(0, keepdim=True)
        total += xn * grads / steps
    return (total / n_noise)[0].numpy()


def deletion_curve(torch, f, x, order, fracs=(0, .05, .1, .2, .3, .5)):
    H = x.shape[-1]; n = H * H; out = []
    with torch.no_grad():
        for fr in fracs:
            xs = x.copy().reshape(x.shape[0], -1)
            xs[:, order[:int(fr * n)]] = 0
            out.append(float(f(torch.from_numpy(xs.reshape(x.shape)[None]).to(DEV)).item()))
    out = np.array(out) / max(out[0], 1e-6)
    return out, float(np.trapezoid(out, fracs) if hasattr(np, "trapezoid") else np.trapz(out, fracs))


GROUP_COLORS = {"post": "#0072B2", "pre": "#56B4E9", "diff": "#CC79A7", "terrain": "#8C6D31", "jrc": "#7F7F7F"}


def shap_flood(explainer, F, k):
    """Exact TreeSHAP values of class k for features F (n, f); handles old (list) and new (n, f, classes) shap output."""
    sv = explainer.shap_values(F, check_additivity=False)
    sv = sv[k] if isinstance(sv, list) else np.asarray(sv)[..., k]
    ev = np.atleast_1d(explainer.expected_value)
    return sv, float(ev[k] if len(ev) > 1 else ev[0])


def rf_xai(rf, chX, thr, cfg, X, Y, chosen, cnn_share, rep, args):
    """TreeSHAP for the RF: global (stratified test pixels) and local (coarse maps on the CNN case patches)."""
    import time
    try:
        import shap
    except ImportError:
        print("shap is not installed: run `pip install shap` and re-run with --rf (RF permutation importance is saved)")
        return
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from src.data.features import build_inputs
    bands, ex = cfg["export"]["bands"], cfg["export"]
    if 2 not in rf.classes_:
        print("RF has no flood class; skip TreeSHAP"); return
    k = list(rf.classes_).index(2)
    explainer = shap.TreeExplainer(rf)
    grp = [CH_GROUP.get(c, c) for c in chX]
    feats = lambda i: np.nan_to_num(np.moveaxis(build_inputs(X[i:i + 1], bands, ex, chX)[0], 0, -1))  # (H, W, f)

    # ---- global: class-stratified sample of valid test pixels
    rng = np.random.default_rng(42)
    n_c = max(args.shap_pixels // 3, 1)
    flatY = Y.reshape(len(Y), -1)
    picks = []
    for c in (0, 1, 2):
        got = np.empty((0, 2), np.int64)
        for _ in range(50):
            cand = np.stack([rng.integers(0, len(Y), 200_000), rng.integers(0, flatY.shape[1], 200_000)], 1)
            got = np.unique(np.concatenate([got, cand[flatY[cand[:, 0], cand[:, 1]] == c]]), axis=0)
            if len(got) >= n_c:
                break
        got = got[rng.permutation(len(got))[:n_c]]
        picks += [(int(a), int(b), c) for a, b in got]
    picks.sort()
    F, cls = [], []
    for i in sorted({a for a, _, _ in picks}):
        fi = feats(i).reshape(-1, len(chX))
        for a, b, c in [q for q in picks if q[0] == i]:
            F.append(fi[b]); cls.append(c)
    F, cls = np.array(F, np.float64), np.array(cls)
    t0 = time.time()
    sv0, ev = shap_flood(explainer, F[:30], k)
    per = (time.time() - t0) / max(len(F[:30]), 1)
    n_case = len(chosen) * (len(range(args.shap_stride // 2, Y.shape[-1], args.shap_stride)) ** 2)
    print(f"TreeSHAP: {per:.3f} s/pixel -> ~{per * (len(F) + n_case) / 60:.0f} min for {len(F)} + {n_case} pixels")
    sv = np.concatenate([sv0, shap_flood(explainer, F[30:], k)[0]]) if len(F) > 30 else sv0
    add_err = float(np.abs(sv.sum(1) + ev - rf.predict_proba(F)[:, k]).max())
    rows = []
    for j, c in enumerate(chX):
        rows.append({"channel": c, "group": grp[j], "mean_abs_shap_all": float(np.abs(sv[:, j]).mean()),
                     "mean_abs_shap_true_flood": float(np.abs(sv[cls == 2, j]).mean()) if (cls == 2).any() else np.nan,
                     "mean_abs_shap_true_nonflood": float(np.abs(sv[cls != 2, j]).mean()),
                     "mean_shap_true_flood": float(sv[cls == 2, j].mean()) if (cls == 2).any() else np.nan})
    g = pd.DataFrame(rows)
    g["share_of_abs_all"] = g.mean_abs_shap_all / g.mean_abs_shap_all.sum()
    g.to_csv(rep / "tab_rf_shap_global.csv", index=False)
    gg = g.groupby("group", sort=False)[["mean_abs_shap_all", "mean_abs_shap_true_flood", "mean_abs_shap_true_nonflood",
                                         "share_of_abs_all"]].sum()
    gg.to_csv(rep / "tab_rf_shap_global_groups.csv")
    print(f"TreeSHAP global ({len(F)} px, base value {ev:.3f}, additivity max error {add_err:.2e}):")
    print(gg.round(4).to_string())

    # ---- local: coarse SHAP maps on the CNN case patches
    st = args.shap_stride
    H = Y.shape[-1]
    pos = np.arange(st // 2, H, st)
    case_rows, panels = [], []
    for i, a, why in chosen:
        fi = feats(i)
        pr = np.zeros((H * H, 3), np.float32)
        pr[:, rf.classes_.astype(int)] = rf.predict_proba(fi.reshape(-1, len(chX)))
        pf = pr[:, 2].reshape(H, H) >= thr
        Fg = fi[np.ix_(pos, pos)].reshape(-1, len(chX)).astype(np.float64)
        svg, _ = shap_flood(explainer, Fg, k)
        e = float(np.abs(svg.sum(1) + ev - rf.predict_proba(Fg)[:, k]).max())
        svg = svg.reshape(len(pos), len(pos), -1)
        gmaps = {G: svg[..., [j for j, x in enumerate(grp) if x == G]].sum(-1) for G in dict.fromkeys(grp)}
        y, val = Y[i], Y[i] != 255
        lab = y == 2
        mask = ((lab | pf) & val)[np.ix_(pos, pos)]
        if not mask.any():
            mask = val[np.ix_(pos, pos)]
        tot = sum(np.abs(m)[mask].sum() for m in gmaps.values())
        share = {G: float(np.abs(m)[mask].sum() / max(tot, 1e-12)) for G, m in gmaps.items()}
        case_rows.append({"aoi": a, "case": why, "patch": i, "rf_tp_px": int((pf & lab & val).sum()),
                          "rf_fp_px": int((pf & ~lab & val).sum()), "rf_fn_px": int((~pf & lab & val).sum()),
                          "additivity_max_error": e, **{f"share_{G}": v for G, v in share.items()}})
        d = decode(X[i:i + 1], bands, ex)
        panels.append((a, why, d["post_VV"][0], y, pf, val, gmaps))
    cr = pd.DataFrame(case_rows)
    cr.to_csv(rep / "tab_rf_shap_cases.csv", index=False)
    print(cr.round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    gnames = list(panels[0][6]) if panels else []
    fig, axs = plt.subplots(len(panels), 3 + len(gnames), figsize=(2.15 * (3 + len(gnames)), 2.25 * len(panels)), squeeze=False)
    lab_cmap = ListedColormap(["#f0f0f0", "#08306b", "#6baed6"])
    for r, (a, why, post, y, pfl, val, gmaps) in enumerate(panels):
        err = np.full(y.shape + (3,), 0.92)
        err[(pfl & (y == 2))] = (0.0, 0.62, 0.45)
        err[(pfl & (y != 2) & val)] = (0.84, 0.37, 0.0)
        err[(~pfl & (y == 2))] = (0.0, 0.45, 0.70)
        err[~val] = 1.0
        vmax = max(float(np.abs(m).max()) for m in gmaps.values()) + 1e-9
        ims = [(post, "gray", (-25, 0), "post VV (dB)"), (np.where(val, y, 0), lab_cmap, (0, 2), "label"),
               (err, None, None, "RF D: TP green, FP orange, FN blue")]
        ims += [(np.kron(m, np.ones((st, st)))[:H, :H], "RdBu_r", (-vmax, vmax), f"SHAP {G} (red = raises p(flood))")
                for G, m in gmaps.items()]
        for c, (im, cmap, lim, title) in enumerate(ims):
            ax = axs[r, c]
            ax.imshow(im, cmap=cmap, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1],
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=7)
        axs[r, 0].set_ylabel(f"{a}\n({why})", fontsize=7)
    fig.tight_layout(); fig.savefig(rep / "fig_xai_cases_rf.png", dpi=250); plt.close(fig)

    # ---- channel-group shares: U-Net IG vs RF TreeSHAP on the same patches
    groups = [G for G in ("post", "pre", "diff", "terrain") if G in gnames]
    fig, ax = plt.subplots(figsize=(7, 0.55 * 2 * max(len(cr), 1) + 1))
    labels, ypos = [], 0
    for j, row in cr.iterrows():
        cnn = cnn_share[cnn_share.aoi == row.aoi]
        for name, vals in (("U-Net IG", cnn.iloc[0] if len(cnn) else None), ("RF SHAP", row)):
            left = 0
            for G in groups:
                v = 0 if vals is None else float(vals.get(G, vals.get(f"share_{G}", 0)))
                ax.barh(ypos, v, left=left, color=GROUP_COLORS[G], label=G if ypos == 0 else None, height=0.8)
                left += v
            labels.append(f"{row.aoi} - {name}"); ypos += 1
        ypos += 0.5
    ticks, t = [], 0
    for j in range(len(cr)):
        ticks += [t, t + 1]; t += 2.5
    ax.set_yticks(ticks, labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("share of |attribution| inside label- or predicted-flood pixels")
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(rep / "fig_channel_share_compare.png", dpi=250); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g.mean_abs_shap_true_flood, 0.4, color=[GROUP_COLORS.get(G, "0.5") for G in g.group], label="true flood pixels")
    ax.bar(xs + 0.2, g.mean_abs_shap_true_nonflood, 0.4, color=[GROUP_COLORS.get(G, "0.5") for G in g.group], alpha=0.45,
           label="other / permanent pixels")
    ax.set_xticks(xs, g.channel, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("mean |SHAP| on p(flood)")
    ax.set_title(f"RF D TreeSHAP on {len(F)} class-stratified test pixels", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(rep / "fig_rf_shap_global.png", dpi=250); plt.close(fig)


DEV = None


def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    global DEV
    import torch
    from scipy.stats import spearmanr
    from src.data.dataset import PatchStore
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2, help="permutations per group and seed")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--rf", action="store_true", help="also RF D: permutation importance + TreeSHAP (refits RF on the pool)")
    ap.add_argument("--shap-pixels", type=int, default=1800, help="class-stratified test pixels for global TreeSHAP")
    ap.add_argument("--shap-stride", type=int, default=16, help="grid step (px) of the TreeSHAP case maps")
    ap.add_argument("--reuse-perm", action="store_true",
                    help="reuse the CNN rows of an earlier tab_permutation_importance_runs.csv (same perms, rng 42)")
    ap.add_argument("--max-patches", type=int, default=0, help="testing only")
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = drive or Path(cfg["project"]["drive_root"])
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    runs = drive / "outputs" / "runs_v2"
    rep = outputs / "report" / "xai"; rep.mkdir(parents=True, exist_ok=True)
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv = _mod("12_cv_v2")
    store = PatchStore(drive / "data" / "patches_v2test", "test")
    X, Y = store.X, store.Y
    if args.max_patches:
        X, Y = X[:args.max_patches], Y[:args.max_patches]
    bands = cfg["export"]["bands"]
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"test: {len(X)} patches; device {DEV}")

    # ---------------- 1. grouped permutation importance
    rows = []
    rng = np.random.default_rng(42)
    old_p = rep / "tab_permutation_importance_runs.csv"
    reuse = set()
    if args.reuse_perm and old_p.exists():
        old = pd.read_csv(old_p)
        old = old[(old.model != "rf_D") & old.seed.isin(seeds) & (old.repeat < args.repeats)]
        rows += old.to_dict("records")
        reuse = set(zip(old.model, old.seed))
        print(f"reusing {len(old)} CNN permutation rows from {old_p.name}")
    perms = {(g, r): rng.permutation(len(X)) for g in GROUPS for r in range(args.repeats)}   # same perms for every model
    for arch, tag in (("unet", ""), ("deeplabv3plus", "_dlv3p")):
        for sd in seeds:
            p = runs / f"final_D{tag}_s{sd}" / "LOCK.json"
            if not p.exists() or (arch, sd) in reuse:
                continue
            lock = json.loads(p.read_text()); lock["_run_dir"] = str(p.parent)
            run = Runner(cv, cfg, lock, DEV)
            base = pooled_scores(run, X, Y)
            for g, members in GROUPS.items():
                bi = [bands.index(b) for b in members]
                for r in range(args.repeats):
                    s = pooled_scores(run, X, Y, perms[(g, r)], bi)
                    rows.append({"model": arch, "seed": sd, "group": g, "repeat": r,
                                 **{f"base_{k}": v for k, v in base.items()}, **{f"perm_{k}": v for k, v in s.items()},
                                 "drop_f2": base["f2"] - s["f2"], "drop_iou": base["iou"] - s["iou"]})
            print(f"  {arch} seed {sd}: base F2 {base['f2']:.3f}; " +
                  ", ".join(f"{g} drop {np.mean([r['drop_f2'] for r in rows if r['model'] == arch and r['seed'] == sd and r['group'] == g]):.3f}"
                            for g in GROUPS))
    if args.rf:
        b14 = _mod("14_baselines_v2")
        folds = pd.read_csv(outputs / "cv_v2_folds.csv", dtype={"aoi_id": str, "cv_group": str})
        excl = cv.read_excluded([outputs / "visual_check_exclude.csv", outputs / "visual_check_v2pool_exclude.csv"])
        pool = cv.pool_store(drive, folds, excl)
        rf_thr = json.loads((outputs / "baselines_v2_rf_thresholds.json").read_text())["rf_D"]
        print("fitting RF D (seed 42) on the pool ...")
        P = b14.fit(pool, np.arange(len(pool)), cfg, ["rf_D"], 60, 42)
        del pool
        rf, rf_ch = P["_rf_D"], cfg["input_sets"][b14.rf_set("rf_D")]
        rf_scores = lambda Xp: rf_pooled_scores(rf, rf_ch, cfg, Xp, Y, rf_thr)
        base = rf_scores(X)
        t_csv = outputs / "baselines_v2_test.csv"
        if t_csv.exists() and not args.max_patches:
            t = pd.read_csv(t_csv)
            t = t[(t.method == "rf_D_t") & (t.key == "all")]
            if len(t):
                ok = abs(float(t.flood_f2.iloc[0]) - base["f2"]) < 1e-6
                print(f"  RF refit check: F2 {base['f2']:.4f} vs locked test {float(t.flood_f2.iloc[0]):.4f} -> "
                      f"{'identical model' if ok else 'MISMATCH (report this)'}")
        for g, members in GROUPS.items():
            bi = [bands.index(b) for b in members]
            for r in range(args.repeats):
                Xp = X.copy(); Xp[:, bi] = X[perms[(g, r)]][:, bi]
                s = rf_scores(Xp)
                del Xp
                rows.append({"model": "rf_D", "seed": 42, "group": g, "repeat": r, **{f"base_{k}": v for k, v in base.items()},
                             **{f"perm_{k}": v for k, v in s.items()}, "drop_f2": base["f2"] - s["f2"], "drop_iou": base["iou"] - s["iou"]})
        print(f"  rf_D: base F2 {base['f2']:.3f}")
    pi = pd.DataFrame(rows)
    pi.to_csv(rep / "tab_permutation_importance_runs.csv", index=False)
    summ = pi.groupby(["model", "group"])[["drop_f2", "drop_iou"]].agg(["mean", "std", "count"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(rep / "tab_permutation_importance.csv")
    print(summ.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    names = {"unet": "U-Net D", "deeplabv3plus": "DeepLabV3+ D", "rf_D": "RF D (CV thr.)"}
    colors = {"unet": "#0072B2", "deeplabv3plus": "#E69F00", "rf_D": "#009E73"}
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    models = [m for m in ("unet", "deeplabv3plus", "rf_D") if m in pi.model.unique()]
    w = 0.8 / max(len(models), 1)
    for ax, met in zip(axs, ("drop_f2", "drop_iou")):
        for j, m in enumerate(models):
            s = summ.loc[m].reindex(list(GROUPS))
            ax.bar(np.arange(len(GROUPS)) - 0.4 + w / 2 + j * w, s[f"{met}_mean"], w, yerr=s[f"{met}_std"].fillna(0),
                   color=colors[m], label=names[m], error_kw={"lw": 0.7})
        ax.set_xticks(range(len(GROUPS)), ["post-event\nSAR", "pre-event\nSAR", "terrain\n(DEM/HAND/slope)"], fontsize=8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylabel(f"drop in test {'F2' if met == 'drop_f2' else 'IoU'} when permuted")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Grouped permutation importance on the test (mean ± SD over seeds and repeats)", fontsize=9)
    fig.tight_layout(); fig.savefig(rep / "fig_permutation_importance.png", dpi=300); plt.close(fig)

    # ---------------- 2. case patches with the U-Net seed-42 model
    p = runs / "final_D_s42" / "LOCK.json"
    lock = json.loads(p.read_text()); lock["_run_dir"] = str(p.parent)
    run = Runner(cv, cfg, lock, DEV)
    aoi = store.aoi[:len(X)]; win = store.windows[:len(X)]
    tp, fp, fn = (np.zeros(len(X), np.int64) for _ in range(3))
    for b0 in range(0, len(X), 16):                   # batched: the whole test as float32 needs > 8 GB of RAM
        pfb = run.proba(run.inputs(X[b0:b0 + 16]))[:, 2] >= run.thr
        lb, vb = Y[b0:b0 + 16] == 2, Y[b0:b0 + 16] != 255
        tp[b0:b0 + 16] = (pfb & lb & vb).sum((1, 2)); fp[b0:b0 + 16] = (pfb & ~lb & vb).sum((1, 2))
        fn[b0:b0 + 16] = (~pfb & lb & vb).sum((1, 2))
    print(f"case selection done ({len(X)} patches)")
    chosen = []
    for a, mode, why in CASES:
        idx = np.flatnonzero(aoi == a)
        if not len(idx):
            continue
        score = {"fn": fn, "fp": fp, "tp": tp}[mode][idx]
        chosen.append((int(idx[score.argmax()]), a, why))
    if not chosen:                                    # synthetic or partial data: take the two worst patches
        chosen = [(int(i), str(aoi[i]), "largest error") for i in np.argsort(-(fp + fn))[:2]]
    rand_model = cv.build_model(run.c, len(run.channels), pretrained=False)
    torch.manual_seed(0)
    for m in rand_model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    rand_model = rand_model.to(DEV).eval()
    rows, del_rows, share_rows, panels = [], [], [], []
    run.model.float()
    for i, a, why in chosen:
        xin = run.inputs(X[i:i + 1])[0]
        pfi = run.proba(xin[None])[0, 2] >= run.thr
        labi, vali = Y[i] == 2, Y[i] != 255
        mask = (labi | pfi) & vali
        if mask.sum() == 0:
            mask = vali
        print(f"  case {a} ({why}): occlusion, IG, sanity, deletion ...")
        f = target_fn(torch, run.model, mask)
        occ, base = occlusion(torch, f, xin)
        ig = integrated_gradients(torch, f, xin)
        ig_r = integrated_gradients(torch, target_fn(torch, rand_model, mask), xin)
        ig_map, ig_rmap = np.abs(ig).sum(0), np.abs(ig_r).sum(0)
        rho = float(spearmanr(ig_map.ravel(), ig_rmap.ravel())[0])
        absig = np.abs(ig)[:, mask]
        tot = absig.sum()
        share = {}
        for c, ch in enumerate(run.channels):
            share[CH_GROUP.get(ch, ch)] = share.get(CH_GROUP.get(ch, ch), 0) + float(absig[c].sum() / max(tot, 1e-12))
        share_rows.append({"aoi": a, "window": win[i], "case": why, **share})
        orders = {"occlusion": np.argsort(-occ.ravel()), "integrated_gradients": np.argsort(-np.clip(ig.sum(0), 0, None).ravel())}
        rr = np.random.default_rng(0)
        for name, o in orders.items():
            curve, auc = deletion_curve(torch, f, xin, o)
            del_rows.append({"aoi": a, "case": why, "method": name, "deletion_auc": auc, **{f"f{k}": v for k, v in enumerate(curve)}})
        aucs = [deletion_curve(torch, f, xin, rr.permutation(xin.shape[-1] ** 2))[1] for _ in range(3)]
        del_rows.append({"aoi": a, "case": why, "method": "random", "deletion_auc": float(np.mean(aucs))})
        cm = np.array([[tp[i], fp[i], fn[i]]])
        rows.append({"aoi": a, "window": win[i], "patch": i, "case": why, "target_p_flood": base, "tp_px": int(tp[i]),
                     "fp_px": int(fp[i]), "fn_px": int(fn[i]), "ig_spearman_trained_vs_random": rho})
        d = decode(X[i:i + 1], bands, cfg["export"])
        panels.append((a, win[i], why, d["post_VV"][0], d["pre_VV"][0], Y[i], pfi, vali, occ, np.clip(ig.sum(0), 0, None)))
    pd.DataFrame(rows).to_csv(rep / "tab_xai_cases.csv", index=False)
    pd.DataFrame(del_rows).to_csv(rep / "tab_deletion.csv", index=False)
    pd.DataFrame(share_rows).fillna(0).to_csv(rep / "tab_ig_channel_share.csv", index=False)

    if args.rf:
        rf_xai(rf, rf_ch, rf_thr, cfg, X, Y, chosen, pd.DataFrame(share_rows).fillna(0), rep, args)

    from matplotlib.colors import ListedColormap
    fig, axs = plt.subplots(len(panels), 6, figsize=(13, 2.25 * len(panels)), squeeze=False)
    lab_cmap = ListedColormap(["#f0f0f0", "#08306b", "#6baed6"])
    for r, (a, wname, why, post, pre, y, pfl, val, occ, igp) in enumerate(panels):
        err = np.full(y.shape + (3,), 0.92)
        err[(pfl & (y == 2))] = (0.0, 0.62, 0.45)      # TP green
        err[(pfl & (y != 2) & val)] = (0.84, 0.37, 0.0)  # FP orange
        err[(~pfl & (y == 2))] = (0.0, 0.45, 0.70)     # FN blue
        err[~val] = 1.0
        ims = [(post, "gray", (-25, 0), "post VV (dB)"), (pre, "gray", (-25, 0), "pre VV (dB)"),
               (np.where(val, y, 0), lab_cmap, (0, 2), "label (other/perm./flood)"), (err, None, None, "U-Net: TP green, FP orange, FN blue"),
               (occ, "RdBu_r", (-np.abs(occ).max(), np.abs(occ).max()), "occlusion (red = raises p(flood))"),
               (igp, "magma", (0, np.percentile(igp, 99.5) + 1e-12), "IG+SmoothGrad (positive)")]
        for c, (im, cmap, lim, title) in enumerate(ims):
            ax = axs[r, c]
            ax.imshow(im, cmap=cmap, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=7)
        axs[r, 0].set_ylabel(f"{a}\n{wname.split('_')[-1]} ({why})", fontsize=7)
    fig.tight_layout(); fig.savefig(rep / "fig_xai_cases.png", dpi=250); plt.close(fig)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(del_rows)[["aoi", "method", "deletion_auc"]].round(3).to_string(index=False))
    print(f"wrote outputs to {rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
