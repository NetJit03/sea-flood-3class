"""Phase 7: explainability for a trained U-Net run.

1. Permutation importance (model-agnostic): for each input channel and each channel GROUP, values are
   shuffled across all pixels of a batch (keeps the marginal distribution, breaks the spatial link to
   the label) and the drop in flood IoU / flood-vs-not F1 is measured on a fixed patch subset
   (all flood-containing patches up to a cap + the same number without flood), repeated K times.
   Note: post/pre/diff are correlated (diff = post - pre), so single-channel importance measures the
   UNIQUE contribution of a channel; group importance (e.g. all pre-event information) is easier to read.
2. Seg-Grad-CAM (Grad-CAM adapted to segmentation, Vinogradova et al. 2020): gradient of the summed
   flood logit over predicted-flood pixels w.r.t. a decoder feature map (1/8 resolution), shown for
   the test patches with most flood from different AOIs.

Outputs: outputs/xai/permutation_importance.csv, <drive>/outputs/figures/phase7_*.png
Usage:   python scripts/08_xai.py --run unet_C_s42_aoiall [--split val test] [--repeats 3]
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
from src.data.features import decode  # noqa: E402
from src.eval.metrics import confusion, metrics_from_cm, to_binary  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location("tr", ROOT / "scripts" / "06_train_unet.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

GROUPS = {"post-event SAR": ["post_VV", "post_VH"], "pre-event SAR": ["pre_VV", "pre_VH"],
          "change (post-pre)": ["diff_VV", "diff_VH"], "terrain (DEM, HAND, slope)": ["dem", "hand", "slope"],
          "JRC occurrence": ["jrc_occurrence"]}


def subset(store: PatchStore, cap: int, rng) -> np.ndarray:
    has = np.flatnonzero((store.Y == 2).any(axis=(1, 2)))
    no = np.setdiff1d(np.arange(len(store)), has)
    has = rng.choice(has, size=min(cap, has.size), replace=False) if has.size else has
    no = rng.choice(no, size=min(len(has) if len(has) else cap, no.size), replace=False) if no.size else no
    return np.sort(np.concatenate([has, no]))


@torch.no_grad()
def scores(model, X, Y, device, perm_idx=None, rng=None, bs=16):
    cm = np.zeros((3, 3), np.int64)
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(device)
        if perm_idx:
            flat = x[:, perm_idx].permute(1, 0, 2, 3).reshape(len(perm_idx), -1)
            p = torch.from_numpy(rng.permutation(flat.shape[1])).to(device)
            x[:, perm_idx] = flat[:, p].reshape(len(perm_idx), x.shape[0], x.shape[2], x.shape[3]).permute(1, 0, 2, 3)
        pred = model(x).argmax(1).cpu().numpy().astype(np.uint8)
        cm += confusion(Y[i:i + bs], pred)
    m, b = metrics_from_cm(cm), metrics_from_cm(to_binary(cm), names=("not_flood", "flood"))
    return m["iou_flood"], b["f1_flood"]


def seg_gradcam(model, x, layer):
    acts, grads = {}, {}

    def fwd(m, i, o):                      # tensor hook: safe with in-place ReLUs inside the block
        acts["a"] = o
        o.register_hook(lambda g: grads.__setitem__("g", g))

    h1 = layer.register_forward_hook(fwd)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    pred = logits.argmax(1)
    mask = (pred == 2).float()
    if mask.sum() == 0:
        mask = torch.ones_like(mask)
    (logits[:, 2] * mask).sum().backward()
    h1.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy(), pred.cpu().numpy()


def main(argv=None, patches_root=None, ckpt_root=None, out_dir=None, fig_dir=None, stats_path=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", nargs="*", default=["val", "test"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cap", type=int, default=150, help="max flood-containing patches per split")
    ap.add_argument("--n-cam", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_seed(0)
    drive = Path(cfg["project"]["drive_root"])
    patches_root = patches_root or drive / "data" / "patches"
    ckpt_root = ckpt_root or drive / "checkpoints"
    out_dir = out_dir or ROOT / cfg["paths"]["outputs"] / "xai"
    fig_dir = fig_dir or drive / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads((stats_path or tr.find_stats(cfg)).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(ckpt_root / args.run / "best.pt", map_location=device, weights_only=False)
    ch = ck["channels"]
    model = tr.build_model(cfg, len(ch), pretrained=False).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    rows = []
    for split in args.split:
        if not (patches_root / split).exists():
            continue
        store = PatchStore(patches_root, split)
        rng = np.random.default_rng(0)
        idx = subset(store, args.cap, rng)
        ds = PatchDataset(store, cfg["export"]["bands"], cfg["export"], ch, stats, None)
        X = np.stack([ds[i][0].numpy() for i in idx]); Y = store.Y[idx]
        base_iou, base_f1 = scores(model, X, Y, device)
        print(f"{args.run} {split}: {len(idx)} patches, base IoU_flood {base_iou:.3f}, F1(2x2) {base_f1:.3f}")
        tests = [(c, "channel", [ch.index(c)]) for c in ch]
        tests += [(g, "group", [ch.index(c) for c in cs if c in ch]) for g, cs in GROUPS.items()]
        for name, kind, pidx in tests:
            if not pidx:
                continue
            res = [scores(model, X.copy(), Y, device, pidx, np.random.default_rng(r)) for r in range(args.repeats)]
            iou = np.array([r[0] for r in res]); f1 = np.array([r[1] for r in res])
            rows.append({"run": args.run, "split": split, "kind": kind, "feature": name, "base_iou_flood": base_iou,
                         "drop_iou_flood_mean": base_iou - iou.mean(), "drop_iou_flood_std": iou.std(),
                         "drop_f1_flood_mean": base_f1 - f1.mean(), "n_patches": len(idx), "repeats": args.repeats})
            print(f"  {kind:7s} {name:28s} dIoU {base_iou - iou.mean():+.3f} ± {iou.std():.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"permutation_importance_{args.run}.csv", index=False)
    _plot_importance(df, args.run, fig_dir)

    if "test" in args.split and (patches_root / "test").exists():
        _gradcam_figure(model, PatchStore(patches_root, "test"), cfg, ch, stats, device, args.n_cam, args.run, fig_dir)
    print(f"Saved {out_dir}/permutation_importance_{args.run}.csv and figures in {fig_dir}")
    return 0


def _plot_importance(df, run, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for kind in ("group", "channel"):
        d = df[df.kind == kind]
        if d.empty:
            continue
        feats = d.groupby("feature").drop_iou_flood_mean.mean().sort_values().index.tolist()
        fig, a = plt.subplots(figsize=(6.2, 0.38 * len(feats) + 1.2), constrained_layout=True)
        y = np.arange(len(feats))
        for j, (split, c) in enumerate([("val", "#6baed6"), ("test", "#08519c")]):
            s = d[d.split == split].set_index("feature").reindex(feats)
            if s.drop_iou_flood_mean.notna().any():
                a.barh(y + (j - 0.5) * 0.38, s.drop_iou_flood_mean, 0.38, xerr=s.drop_iou_flood_std, color=c,
                       label=split, error_kw={"lw": 0.8})
        a.set_yticks(y, feats); a.axvline(0, color="#999999", lw=0.8)
        a.set_xlabel("drop in flood IoU when permuted"); a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(f"Permutation importance ({kind}) - {run}", fontsize=9)
        fig.savefig(fig_dir / f"phase7_permutation_{kind}_{run}.png", dpi=150); plt.close(fig)


def _gradcam_figure(model, store, cfg, ch, stats, device, n, run, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    flood = (store.Y == 2).sum(axis=(1, 2))
    order, seen, pick = np.argsort(-flood), set(), []
    for i in order:                                              # most flood, one patch per AOI first
        a = store.meta[i]["aoi_id"]
        if flood[i] and a not in seen:
            pick.append(i); seen.add(a)
        if len(pick) >= n:
            break
    pick += [i for i in order if flood[i] and i not in pick][: max(0, n - len(pick))]
    if not pick:
        return
    ds = PatchDataset(store, cfg["export"]["bands"], cfg["export"], ch, stats, None)
    x = torch.stack([ds[i][0] for i in pick]).to(device)
    cam, pred = seg_gradcam(model, x, model.decoder.blocks[1])
    d = decode(store.X[pick], cfg["export"]["bands"], cfg["export"])
    cmap = ListedColormap(["#d9d9d9", "#08519c", "#e6550d"])
    fig, ax = plt.subplots(len(pick), 5, figsize=(14, 2.9 * len(pick)), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for r, i in enumerate(pick):
        lab = np.where(store.Y[i] == 255, np.nan, store.Y[i].astype(float))
        panels = [(d["post_VV"][r], "post VV (dB)", dict(cmap="gray", vmin=-25, vmax=0)),
                  (d["diff_VV"][r], "post − pre VV (dB)", dict(cmap="RdBu", vmin=-10, vmax=10)),
                  (lab, "reference", dict(cmap=cmap, vmin=-0.5, vmax=2.5, interpolation="nearest")),
                  (pred[r].astype(float), "prediction", dict(cmap=cmap, vmin=-0.5, vmax=2.5, interpolation="nearest")),
                  (d["post_VV"][r], "Seg-Grad-CAM (flood)", dict(cmap="gray", vmin=-25, vmax=0))]
        for c, (img, t, kw) in enumerate(panels):
            ax[r, c].imshow(img, **kw); ax[r, c].set_axis_off()
            ax[r, c].set_title(t if r == 0 else "", fontsize=9)
        ax[r, 4].imshow(cam[r], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        ax[r, 0].text(2, 12, store.meta[i]["name"], color="yellow", fontsize=7)
    fig.suptitle(f"{run} - test patches (reference/prediction: grey other, blue permanent, orange flood)", fontsize=10)
    fig.savefig(fig_dir / f"phase7_gradcam_{run}.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
