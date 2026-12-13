"""Phase 3: patches, normalisation statistics and descriptive statistics.

Inputs : Drive export folder (<name>.tif + <name>_label.tif from 02b), outputs/phase2_manifest.csv
Outputs: <drive_root>/data/patches/<split>/<name>.npz   (X int16 [N,10,256,256], Y uint8 [N,256,256], rc, meta)
         outputs/norm_stats.json                       (train-only mean/std per input channel)
         outputs/phase3_class_counts.csv               (pixels per class, per split and AOI)
         outputs/phase3_features_by_class.csv          (train: backscatter/terrain statistics per class)
         <drive_root>/outputs/figures/phase3_*.png     (histograms by class, class share per split)

Usage (Colab, after 02b):  python scripts/04_make_patches.py
v2 test windows (no norm stats, nothing of v1 overwritten):
    python scripts/04_make_patches.py --tag _v2test      # -> data/patches_v2test/test/*.npz
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import CHANNELS, decode, running_stats  # noqa: E402
from src.data.patches import window_to_arrays  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402

CLASS_NAMES = {0: "other", 1: "permanent", 2: "flood"}
DESC_CH = ["post_VV", "post_VH", "pre_VV", "diff_VV", "diff_VH", "hand", "slope", "dem"]


def main(stacks: Path | None = None, patches_root: Path | None = None, out: Path | None = None,
         fig_dir: Path | None = None, tag: str = "") -> int:
    cfg = load_config()
    set_seed(cfg["train"]["seeds"][0])
    pc, ex = cfg["patch"], cfg["export"]
    bands = ex["bands"]
    drive_root = Path(cfg["project"]["drive_root"])
    stacks = stacks or drive_root.parent / (cfg["project"]["gee_export_folder"] + tag)
    patches_root = patches_root or drive_root / "data" / f"patches{tag}"
    out = out or ROOT / cfg["paths"]["outputs"]
    fig_dir = fig_dir or drive_root / "outputs" / "figures"
    man = pd.read_csv(out / f"phase2{tag}_manifest.csv", dtype=str).fillna("")

    rng = np.random.default_rng(0)
    norm_samples = {c: [] for c in CHANNELS}
    desc_samples = {k: {c: [] for c in DESC_CH} for k in CLASS_NAMES}
    counts, missing = [], []
    for w in man.itertuples(index=False):
        st, lb = stacks / f"{w.name}.tif", stacks / f"{w.name}_label.tif"
        if not (st.exists() and lb.exists()):
            missing.append(w.name)
            continue
        is_train = w.split == "train"
        X, Y, rc, P = window_to_arrays(str(st), str(lb), pc["size"], pc["min_valid_frac"], is_train,
                                    pc["keep_noflood_frac"], seed=zlib.crc32(w.name.encode()) % 2**31)
        if X is None:
            continue
        d = patches_root / w.split
        d.mkdir(parents=True, exist_ok=True)
        meta = {k: getattr(w, k) for k in ("name", "aoi_id", "storm_group", "split", "label_quality", "kind")}
        np.savez_compressed(d / f"{w.name}.npz", X=X, Y=Y, P=P, rc=np.array(rc, np.int16), meta=json.dumps(meta))

        cnt = {k: int((Y == k).sum()) for k in (0, 1, 2, 255)}
        counts.append({**meta, "n_patches": len(rc), "other": cnt[0], "permanent": cnt[1], "flood": cnt[2], "ignore": cnt[255]})

        if is_train:   # sample pixels for normalisation (all valid) and per-class descriptive statistics
            dec = decode(X, bands, ex)
            valid = Y != 255
            idx = np.flatnonzero(valid)
            take = rng.choice(idx, size=min(20000, idx.size), replace=False) if idx.size else idx
            for c in CHANNELS:
                norm_samples[c].append(dec[c].reshape(-1)[take])
            for k in CLASS_NAMES:
                ik = np.flatnonzero(Y.reshape(-1) == k)
                tk = rng.choice(ik, size=min(5000, ik.size), replace=False) if ik.size else ik
                for c in DESC_CH:
                    desc_samples[k][c].append(dec[c].reshape(-1)[tk])
        print(f"{w.name:28s} {w.split:5s} patches={len(rc):2d} flood_px={cnt[2]:>9,d}")

    out.mkdir(parents=True, exist_ok=True)
    cnt_df = pd.DataFrame(counts)
    cnt_df.to_csv(out / f"phase3{tag}_class_counts.csv", index=False)
    if tag and not norm_samples["post_VV"]:
        # evaluation-only windows (e.g. v2 test): no normalisation statistics from them, by design
        if len(cnt_df):
            print(cnt_df.groupby("aoi_id")[["n_patches", "other", "permanent", "flood", "ignore"]].sum().to_string())
        print(f"Saved {len(cnt_df)} windows -> {patches_root}; no train windows, norm stats untouched")
        return 0
    if not norm_samples["post_VV"]:
        print("No training windows found - run 02b first.", f"missing: {missing[:5]}")
        return 1
    stats = running_stats(norm_samples)
    (out / "norm_stats.json").write_text(json.dumps(stats, indent=2))

    rows = []
    for k, name in CLASS_NAMES.items():
        for c in DESC_CH:
            v = np.concatenate(desc_samples[k][c]) if desc_samples[k][c] else np.array([])
            v = v[np.isfinite(v)]
            if v.size:
                rows.append({"class": name, "feature": c, "n": v.size, "mean": v.mean(), "std": v.std(),
                             "p10": np.percentile(v, 10), "median": np.median(v), "p90": np.percentile(v, 90)})
    desc = pd.DataFrame(rows).round(3)
    desc.to_csv(out / "phase3_features_by_class.csv", index=False)

    agg = cnt_df.groupby("split")[["n_patches", "other", "permanent", "flood", "ignore"]].sum()
    lab = agg[["other", "permanent", "flood"]]
    share = lab.div(lab.sum(axis=1), axis=0)
    print("\nPatches and pixels per split:\n", agg.to_string())
    print("\nClass share of labelled pixels:\n", share.round(4).to_string())
    print("\nTrain features by class (median):\n", desc.pivot(index="feature", columns="class", values="median").to_string())

    fig_dir.mkdir(parents=True, exist_ok=True)
    _figures(desc_samples, share, fig_dir)
    if missing:
        print(f"\n{len(missing)} windows without stack/label yet: {missing[:10]}")
    print(f"\nSaved patches -> {patches_root}, stats -> {out}, figures -> {fig_dir}")
    return 0


def _figures(desc_samples, share, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"other": "#9e9e9e", "permanent": "#08519c", "flood": "#e6550d"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for a, c, xl in [(ax[0], "post_VV", "post-event VV (dB)"), (ax[1], "post_VH", "post-event VH (dB)"),
                     (ax[2], "diff_VV", "post − pre VV (dB)")]:
        for k, name in CLASS_NAMES.items():
            v = np.concatenate(desc_samples[k][c]) if desc_samples[k][c] else np.array([])
            v = v[np.isfinite(v)]
            if v.size:
                a.hist(v, bins=80, range=(-30, 5) if c != "diff_VV" else (-15, 10), density=True,
                       histtype="step", lw=1.6, color=colors[name], label=name)
        a.set_xlabel(xl); a.set_ylabel("density"); a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False)
    fig.suptitle("Training pixels by class (sampled)", fontsize=10)
    fig.savefig(fig_dir / "phase3_backscatter_by_class.png", dpi=150)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(5.5, 3.2), constrained_layout=True)
    share = share.reindex(["train", "val", "test"]).dropna(how="all")
    left = np.zeros(len(share))
    for name in ["other", "permanent", "flood"]:
        a.barh(share.index, share[name], left=left, color=colors[name], label=name)
        left += share[name].to_numpy()
    a.set_xlabel("share of labelled pixels"); a.invert_yaxis(); a.legend(frameon=False, ncol=3, loc="lower center",
                                                                        bbox_to_anchor=(0.5, 1.0))
    a.spines[["top", "right"]].set_visible(False)
    fig.savefig(fig_dir / "phase3_class_share.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--tag", default="")
    raise SystemExit(main(tag=_ap.parse_args().tag))
