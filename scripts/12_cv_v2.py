"""Phase 9c: grouped K-fold CV on the v2 POOL, threshold choice, final retrain (DESIGN rows 41-45).

POOL = all v1 windows (old train + val + test) + v2 pool windows (Johor, Sumatra), minus the
train/val windows rated "major" in the visual check. The v2 TEST (data/patches_v2test) is never read
here: it is opened once, by scripts/13_test_v2.py, after the final model and threshold are locked.

  python scripts/12_cv_v2.py folds                        # outputs/cv_v2_folds.csv (AOI -> group -> fold)
  python scripts/12_cv_v2.py train --set B                # all folds of set B (skips finished folds; resumes)
  python scripts/12_cv_v2.py train --set B --folds 0,1    # only some folds (several Colab sessions)
  python scripts/12_cv_v2.py train --set D --arch deeplabv3plus   # same recipe, DeepLabV3+ decoder (row 52)
  python scripts/12_cv_v2.py summary                      # every set: pooled out-of-fold metrics + F2 threshold
  python scripts/12_cv_v2.py final --set B --seed 42      # retrain on the whole pool, threshold from CV;
                                                          # repeat with --seed 1337, 2026, 2718, 3141 (rows 47, 51)

Per fold: normalisation stats and curriculum difficulty from the fold's TRAINING windows only;
checkpoint = epoch with the best validation flood F2 (over thresholds); out-of-fold predictions are
kept as a joint histogram (true class x p_flood bin x other/permanent) per AOI, so the threshold and
all 3-class metrics can be computed later without saving probabilities.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import PatchDataset, PatchStore  # noqa: E402
from src.data.features import CHANNELS, decode, running_stats  # noqa: E402
from src.eval.metrics import metrics_from_cm  # noqa: E402
from src.train.cv import (N_BINS, assign_folds, cm_at_threshold, curriculum_weights, flood_scores,  # noqa: E402
                          joint_hist, pick_threshold, threshold_table, window_difficulty)
from src.train.losses import CELovaszLoss, class_weights_inv_sqrt  # noqa: E402
from src.utils import load_config, load_events_v2, set_seed, site_clusters  # noqa: E402
from src.utils.seed import seed_worker  # noqa: E402

V1_SPLITS = ("train", "val", "test")
ARCH_TAG = {"unet": "", "deeplabv3plus": "_dlv3p"}   # DESIGN row 52: run names cv_{set}{tag}_s.., final_{set}{tag}_s..
FINAL_SEEDS = [42, 1337, 2026, 2718, 3141]   # DESIGN rows 47 and 51: every one is trained and tested; mean +- SD


# ------------------------------------------------------------------ data
def window_centres(outputs: Path, tags=("", "_v2pool")) -> pd.DataFrame:
    import geopandas as gpd
    parts = []
    for t in tags:
        p = outputs / f"phase2{t}_windows.geojson"
        if p.exists():
            w = gpd.read_file(p)
            c = w.geometry.to_crs(3857).centroid.to_crs(4326)
            parts.append(pd.DataFrame({"aoi_id": w["aoi_id"].values, "name": w["name"].values,
                                       "lon": c.x.values, "lat": c.y.values}))
    if not parts:
        raise FileNotFoundError(f"no phase2*_windows.geojson in {outputs}")
    return pd.concat(parts, ignore_index=True)


def make_folds(ev: pd.DataFrame, win: pd.DataFrame, k: int, km: float, seed: int) -> pd.DataFrame:
    pool = ev[(ev.status != "excluded") & (ev.split_v2 == "pool")]
    pool = pool[pool.aoi_id.isin(win.aoi_id)]                      # only AOIs with exported windows
    cl = site_clusters(pool, km=km, windows=win)
    df = pd.DataFrame({"aoi_id": list(cl), "cv_group": list(cl.values())})
    df["n_windows"] = df.aoi_id.map(win.groupby("aoi_id").size()).astype(int)
    g = df.groupby("cv_group", as_index=False).n_windows.sum().rename(columns={"n_windows": "n_patches"})
    fmap = assign_folds(g, k, "n_patches", seed)
    df["fold"] = df.cv_group.map(fmap)
    return df.sort_values(["fold", "cv_group", "aoi_id"]).reset_index(drop=True)


def read_excluded(paths: list[Path]) -> set[str]:
    out = set()
    for p in paths:
        if p.exists():
            out |= set(pd.read_csv(p, dtype=str)["name"].dropna())
    return out


def pool_store(drive: Path, folds: pd.DataFrame, excluded: set[str]) -> PatchStore:
    sources = [(drive / "data" / "patches", s) for s in V1_SPLITS] + [(drive / "data" / "patches_v2pool", "pool")]
    return PatchStore(None, sources, aoi_ids=list(folds.aoi_id), exclude_windows=excluded)


def fold_stats(store: PatchStore, idx: np.ndarray, bands, ex, n_patch: int, seed: int) -> dict:
    """Mean/std per channel from a random sample of the fold's TRAINING patches (valid pixels)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(n_patch, len(idx)), replace=False)
    samples = {c: [] for c in CHANNELS}
    for i in pick:
        d = decode(store.X[i], bands, ex)
        d["diff_VV"], d["diff_VH"] = d["post_VV"] - d["pre_VV"], d["post_VH"] - d["pre_VH"]
        take = rng.choice(store.X.shape[-1] * store.X.shape[-2], 2000, replace=False)
        for c in CHANNELS:
            samples[c].append(d[c].reshape(-1)[take])
    return running_stats(samples)


# ------------------------------------------------------------------ checkpoints
def atomic_save(obj, path: Path) -> None:
    """Write to a temp file, then rename: a stop or disconnect mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def try_load(path: Path, device):
    """Checkpoint or None if it is unreadable (e.g. truncated by a disconnect before Drive synced it)."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except Exception as e:  # noqa: BLE001
        bad = path.with_name(path.name + ".corrupt")
        os.replace(path, bad)
        print(f"WARNING: {path} is unreadable ({type(e).__name__}); moved to {bad.name}; this fold restarts from epoch 0")
        return None


# ------------------------------------------------------------------ model
def build_model(cfg: dict, in_ch: int, pretrained: bool = True):
    import segmentation_models_pytorch as smp
    t = cfg["train"]
    kw = dict(encoder_name=t["encoder"], encoder_weights=t["encoder_weights"] if pretrained else None,
              in_channels=in_ch, classes=3)
    arch = t.get("model", "unet")
    if arch == "unet":
        return smp.Unet(**kw)
    if arch == "deeplabv3plus":          # same encoder and weights, ASPP decoder (DESIGN row 52)
        return smp.DeepLabV3Plus(**kw)
    raise ValueError(f"unknown model {arch}")


@torch.no_grad()
def predict_hists(model, loader, aoi_of, device, loss_fn=None):
    """Joint histograms over the loader: overall and per AOI (aoi_of: AOI id per dataset item, in order).
    With loss_fn also returns the mean validation loss (same loss as training) for the loss curves."""
    model.eval()
    tot, per, k, losses = np.zeros((3, N_BINS, 2), np.int64), {}, 0, []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True)).float()
        if loss_fn is not None:
            losses.append(loss_fn(logits, y.to(device)).item())
        p = logits.softmax(1).cpu().numpy()
        y = y.numpy()
        for j in range(len(y)):
            h = joint_hist(p[j:j + 1], y[j:j + 1])
            tot += h
            a = aoi_of[k]; per[a] = per.get(a, 0) + h; k += 1
    if loss_fn is not None:
        return tot, per, float(np.mean(losses)) if losses else float("nan")
    return tot, per


def run_training(cfg, store: PatchStore, tr_idx, va_idx, input_set: str, seed: int, rdir: Path, cdir: Path,
                 epochs: int, early_stop: bool, pretrained: bool = True, max_steps: int | None = None,
                 stats: dict | None = None) -> dict:
    """One training run (a fold, or the final model when va_idx is empty)."""
    t, tv = cfg["train"], cfg["train_v2"]
    rdir.mkdir(parents=True, exist_ok=True); cdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "result.json").exists():
        print(f"[skip] {rdir.name} already finished"); return json.loads((rdir / "result.json").read_text())
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ex, bands, ch = cfg["export"], cfg["export"]["bands"], cfg["input_sets"][input_set]
    if stats is None:
        sp = rdir / "norm_stats.json"
        stats = json.loads(sp.read_text()) if sp.exists() else fold_stats(store, tr_idx, bands, ex, tv["norm_sample_patches"], seed)
        sp.write_text(json.dumps(stats, indent=2))
    dp = rdir / "difficulty.csv"
    if dp.exists():
        diff = pd.read_csv(dp, index_col=0)["invisible_frac"]
    else:
        diff = window_difficulty(store.X, store.Y, store.windows, bands, ex, idx=tr_idx)
        diff.to_csv(dp)
    win_tr = store.windows[tr_idx]

    ds_tr = PatchDataset(store, bands, ex, ch, stats, tv["augment"], idx=tr_idx)
    sampler = torch.utils.data.WeightedRandomSampler(torch.ones(len(tr_idx), dtype=torch.double), len(tr_idx), replacement=True,
                                                     generator=torch.Generator().manual_seed(seed))
    g = torch.Generator(); g.manual_seed(seed)
    pin = device.type == "cuda"
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=t["batch_size"], sampler=sampler, num_workers=2,
                                        worker_init_fn=seed_worker, generator=g, pin_memory=pin,
                                        drop_last=len(tr_idx) > t["batch_size"])
    has_val = len(va_idx) > 0
    if has_val:
        dl_va = torch.utils.data.DataLoader(PatchDataset(store, bands, ex, ch, stats, None, idx=va_idx),
                                            batch_size=t["batch_size"], shuffle=False, num_workers=2, pin_memory=pin)
        aoi_va = list(store.aoi[va_idx])

    model = build_model(cfg, len(ch), pretrained).to(device)
    cw = class_weights_inv_sqrt(store.Y[tr_idx])
    loss_fn = CELovaszLoss(cw, tv["ce_weight"], tv["lovasz_weight"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=pin)
    n_warm, beta = tv["curriculum_warm_epochs"], tv["f_beta"]
    fb = f"f{beta:g}"

    start, best, best_ep, hist = 0, -1.0, -1, []
    ck = try_load(cdir / "last.pt", device) if (cdir / "last.pt").exists() else None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"]
        print(f"[resume] {rdir.name} from epoch {start}")
    meta = {"run": rdir.name, "arch": t.get("model", "unet"), "input_set": input_set, "channels": ch, "seed": seed, "n_train_patches": int(len(tr_idx)),
            "n_val_patches": int(len(va_idx)), "train_aois": sorted(set(store.aoi[tr_idx])),
            "val_aois": sorted(set(store.aoi[va_idx])) if has_val else [], "class_weights": cw.tolist(),
            "epochs_max": epochs, "loss": "ce_lovasz", "augment": tv["augment"], "curriculum_warm_epochs": n_warm,
            "curriculum_hard_share": tv["curriculum_hard_share"], "device": str(device), "pretrained": pretrained}
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"== {rdir.name} | {device} | train {len(tr_idx)} patches | val {len(va_idx)} patches {meta['val_aois']}")

    for ep in range(start, epochs):
        w = curriculum_weights(win_tr, diff, ep, n_warm, tv["curriculum_hard_share"])
        sampler.weights = torch.as_tensor(w, dtype=torch.double)
        model.train()
        t0, tl, steps = time.time(), [], 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=pin):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl.append(loss.item()); steps += 1
            if max_steps and steps >= max_steps:
                break
        sched.step()
        row = {"epoch": ep, "train_loss": float(np.mean(tl)), "curriculum": ep < n_warm, "lr": sched.get_last_lr()[0]}
        if has_val:
            h, per, vloss = predict_hists(model, dl_va, aoi_va, device, loss_fn)
            tt = threshold_table(h, beta)
            bi = tt[fb].idxmax()
            f05 = flood_scores(cm_at_threshold(h, 0.5))
            m05 = metrics_from_cm(cm_at_threshold(h, 0.5))
            row.update({"val_loss": vloss, "val_" + fb: float(tt.loc[bi, fb]), "val_thr": float(tt.loc[bi, "threshold"]),
                        "val_iou_flood_t050": float(f05["iou"]), "val_recall_flood_t050": float(f05["recall"]),
                        "val_precision_flood_t050": float(f05["precision"]),
                        "val_iou_permanent_t050": float(m05["iou_permanent"]), "val_miou_t050": float(m05["miou"])})
            score = row["val_" + fb]
            if score > best:
                best, best_ep = score, ep
                atomic_save({"model": model.state_dict(), "channels": ch, "epoch": ep, "meta": meta}, cdir / "best.pt")
                np.savez(rdir / "oof_hist.npz", all=h, **{f"aoi__{a}": v for a, v in per.items()})
        else:
            best_ep = ep
            atomic_save({"model": model.state_dict(), "channels": ch, "epoch": ep, "meta": meta}, cdir / "best.pt")
        row["sec"] = time.time() - t0
        hist.append(row)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                     "best": best, "best_ep": best_ep, "hist": hist}, cdir / "last.pt")
        pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
        print(f"  ep {ep:02d} loss {row['train_loss']:.4f}" + (f" val_loss {row['val_loss']:.4f} | flood F2 {row['val_' + fb]:.3f} @ t={row['val_thr']:.2f}"
              f" | @0.5 IoU {row['val_iou_flood_t050']:.3f} R {row['val_recall_flood_t050']:.3f} P {row['val_precision_flood_t050']:.3f}"
              f" | perm IoU {row['val_iou_permanent_t050']:.3f}" if has_val else "") + f" ({row['sec']:.0f}s)"
              + (" *" if has_val and best_ep == ep else "") + (" [curriculum]" if ep < n_warm else ""))
        if early_stop and has_val and ep >= n_warm and ep - max(best_ep, n_warm - 1) >= tv["early_stopping_patience"]:
            print("  early stop"); break
    res = {**meta, "best_epoch": best_ep, "best_val_" + fb: best, "epochs_run": len(hist)}
    (rdir / "result.json").write_text(json.dumps(res, indent=2))
    (cdir / "last.pt").unlink(missing_ok=True)
    return res


# ------------------------------------------------------------------ summary
def summarize(runs_root: Path, out: Path, beta: float, sets="ABCDE", archs=tuple(ARCH_TAG), write: bool = True) -> pd.DataFrame:
    rows, per_rows = [], []
    fb = f"f{beta:g}"
    for s, arch in [(s, a) for a in archs for s in sets]:
        tag = ARCH_TAG[arch]
        fold_dirs = sorted(runs_root.glob(f"cv_{s}{tag}_s*_f*"))
        done = [d for d in fold_dirs if (d / "result.json").exists() and (d / "oof_hist.npz").exists()]
        if not done:
            continue
        h, per = np.zeros((3, N_BINS, 2), np.int64), {}
        for d in done:
            z = np.load(d / "oof_hist.npz")
            if z["all"].shape != h.shape:
                raise SystemExit(f"{d.name}/oof_hist.npz has {z['all'].shape[1]} bins, expected {N_BINS}: it was trained "
                                 f"before the 0.01 threshold grid (DESIGN row 44); delete {d} and its checkpoint folder, then retrain that fold")
            h += z["all"]
            for k in z.files:
                if k.startswith("aoi__"):
                    per[k[5:]] = per.get(k[5:], 0) + z[k]
        thr = pick_threshold(h, beta)
        if thr <= 1 / N_BINS:
            print(f"WARNING set {s} {arch}: best threshold {thr} is the lowest grid edge; the F2 optimum may lie below it")
        tt = threshold_table(h, beta); tt.insert(0, "set", s)
        if write:
            tt.to_csv(out / f"cv_v2_threshold_table_{s}{tag}.csv", index=False)
        for name, t in (("0.50", 0.5), ("cv_" + fb, thr)):
            m = metrics_from_cm(cm_at_threshold(h, t))
            rows.append({"set": s, "arch": arch, "n_folds_done": len(done), "rule": name, "threshold": t, **flood_scores(cm_at_threshold(h, t), beta),
                         "iou_permanent": m["iou_permanent"], "iou_other": m["iou_other"], "miou": m["miou"],
                         "best_epochs": ";".join(str(json.loads((d / "result.json").read_text())["best_epoch"]) for d in done)})
        for a, ha in sorted(per.items()):
            per_rows.append({"set": s, "arch": arch, "aoi_id": a, "threshold": thr, **flood_scores(cm_at_threshold(ha, thr), beta),
                             "flood_px": int(ha[2].sum())})
    res = pd.DataFrame(rows)
    if len(res) and write:
        res.to_csv(out / "cv_v2_summary.csv", index=False)
        pd.DataFrame(per_rows).to_csv(out / "cv_v2_per_aoi.csv", index=False)
    return res


# ------------------------------------------------------------------ CLI
def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folds"); f.add_argument("--k", type=int, default=None); f.add_argument("--km", type=float, default=50.0)
    for name in ("train", "final"):
        p = sub.add_parser(name)
        p.add_argument("--set", choices=list("ABCDE"), required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs", type=int, default=None)
        p.add_argument("--max-steps", type=int, default=None, help="testing: cap steps per epoch")
        p.add_argument("--no-pretrained", action="store_true")
        p.add_argument("--arch", choices=list(ARCH_TAG), default="unet", help="decoder (DESIGN row 52); same encoder and recipe")
        if name == "train":
            p.add_argument("--folds", default="", help="comma list, e.g. 0,1,2 (default all)")
        else:
            p.add_argument("--cv-seed", type=int, default=42, help="seed of the CV runs that give epochs and threshold")
    sub.add_parser("summary")
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = drive or Path(cfg["project"]["drive_root"])
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    runs_root, ckpt_root = drive / "outputs" / "runs_v2", drive / "checkpoints_v2"
    folds_csv = outputs / "cv_v2_folds.csv"
    beta = cfg["train_v2"]["f_beta"]

    if args.cmd == "folds":
        ev = load_events_v2(ROOT / "configs" / "events_v2.csv")
        k = args.k or cfg["cv"]["k"]
        df = make_folds(ev, window_centres(outputs), k, args.km, cfg["cv"]["seed"])
        df.to_csv(folds_csv, index=False)
        print(df.to_string(index=False))
        print(f"\n{df.cv_group.nunique()} groups -> {k} folds; windows per fold: "
              f"{df.groupby('fold').n_windows.sum().to_dict()}\nSaved {folds_csv}")
        return 0
    if args.cmd == "summary":
        res = summarize(runs_root, outputs, beta)
        print(res.round(3).to_string(index=False) if len(res) else "no finished folds yet")
        return 0

    folds = pd.read_csv(folds_csv, dtype={"aoi_id": str, "cv_group": str})
    excl = read_excluded([outputs / "visual_check_exclude.csv", outputs / "visual_check_v2pool_exclude.csv"])
    store = pool_store(drive, folds, excl)
    fold_of = folds.set_index("aoi_id").fold.to_dict()
    pf = np.array([fold_of[a] for a in store.aoi])
    print(f"pool: {len(store)} patches, {len(set(store.windows))} windows, {len(excl)} windows excluded by the visual check")
    ep = args.epochs or cfg["train_v2"]["epochs"]
    cfg["train"]["model"] = args.arch
    tag = ARCH_TAG[args.arch]
    if args.cmd == "train":
        todo = [int(x) for x in args.folds.split(",") if x] or sorted(set(pf))
        for k in todo:
            name = f"cv_{args.set}{tag}_s{args.seed}_f{k}"
            run_training(cfg, store, np.flatnonzero(pf != k), np.flatnonzero(pf == k), args.set, args.seed,
                         runs_root / name, ckpt_root / name, ep, True, not args.no_pretrained, args.max_steps)
        return 0
    # final: whole pool, fixed epochs = median best epoch over finished CV folds + 1, threshold from CV.
    # The CV (seed --cv-seed) fixes epochs and threshold; the final model is trained once per seed in
    # FINAL_SEEDS (DESIGN row 47) and every seed is evaluated on the test (mean +- SD, no picking).
    if args.seed not in FINAL_SEEDS:
        raise SystemExit(f"final seeds are pre-registered as {FINAL_SEEDS} (DESIGN rows 47 and 51)")
    dec_p = outputs / "tune_v2" / "decision.json"
    dec = json.loads(dec_p.read_text()) if dec_p.exists() else None
    hyper = {"lr": cfg["train"]["lr"], "lovasz_weight": cfg["train_v2"]["lovasz_weight"],
             "curriculum_hard_share": cfg["train_v2"]["curriculum_hard_share"]}
    use_dec = dec is not None and dec.get("set") == args.set and args.arch == "unet"   # tuning was for the U-Net only
    if use_dec:
        # DESIGN row 50: the tuning decision (tuned vs default on the held-out decide folds) is binding
        hyper = dec["params_winner"]
        cfg["train"]["lr"] = float(hyper["lr"])
        cfg["train_v2"]["lovasz_weight"] = float(hyper["lovasz_weight"])
        cfg["train_v2"]["curriculum_hard_share"] = float(hyper["curriculum_hard_share"])
        done = [Path(r) / "result.json" for r in dec["runs_winner"]]
        n_ep = args.epochs or int(dec["epochs_winner"])
        thr = float(dec["threshold_winner"])
        print(f"using tuning decision ({dec['winner']}): {hyper}, epochs {n_ep}, threshold {thr}")
    else:
        if dec is None or args.arch != "unet":
            print(f"note: {args.arch}: default hyperparameters (untuned); epochs and threshold from its own CV")
        done = sorted(runs_root.glob(f"cv_{args.set}{tag}_s{args.cv_seed}_f*/result.json"))
        if len(done) < len(set(pf)):
            raise SystemExit(f"only {len(done)}/{len(set(pf))} folds finished for set {args.set}: finish CV first")
        n_ep = args.epochs or int(np.median([json.loads(p.read_text())["best_epoch"] for p in done])) + 1
        s = summarize(runs_root, outputs, beta, sets=args.set, archs=(args.arch,), write=False)
        thr = float(s[s.rule.str.startswith("cv_")].threshold.iloc[0])
    name = f"final_{args.set}{tag}_s{args.seed}"
    res = run_training(cfg, store, np.arange(len(store)), np.array([], int), args.set, args.seed,
                       runs_root / name, ckpt_root / name, n_ep, False, not args.no_pretrained, args.max_steps)
    lock = {"run": name, "arch": args.arch, "input_set": args.set, "seed": args.seed, "cv_seed": args.cv_seed, "epochs": n_ep,
            "threshold_flood": thr, "f_beta": beta, "n_folds": len(done), "final_seeds": FINAL_SEEDS,
            "hyperparameters": hyper, "tuning_winner": dec["winner"] if use_dec else "untuned",
            "locked_at": time.strftime("%Y-%m-%d %H:%M"), "n_pool_patches": len(store),
            "checkpoint": str(ckpt_root / name / "best.pt")}
    (runs_root / name / "LOCK.json").write_text(json.dumps(lock, indent=2))
    print(f"Final model locked: {lock}")
    return 0 if res else 1


if __name__ == "__main__":
    raise SystemExit(main())
