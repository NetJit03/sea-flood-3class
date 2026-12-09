"""Phase 5: train the single U-Net (ResNet34 encoder) with different input sets.

One run = (input set, seed, number of training AOIs). Model selection uses VAL only; the test set
is never touched here (scripts/07_evaluate.py). Every epoch writes history + last checkpoint to
Drive, so a Colab disconnect only costs the current epoch: re-running the same command resumes.

Plan (python scripts/06_train_unet.py --plan):
  stage 1  input ablation  : sets A, B, C, D, E            seed 42, all training AOIs
  stage 2  seed robustness : best set                       seeds 1337, 2026
  stage 3  learning curve  : best set, 2 and 4 training AOIs (6 = stage 1)   seed 42

Usage:
  python scripts/06_train_unet.py --set E --seed 42
  python scripts/06_train_unet.py --stage 1                     # runs all of stage 1, skipping finished runs
  python scripts/06_train_unet.py --stage 2 --best-set C
  python scripts/06_train_unet.py --stage 3 --best-set C
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import PatchDataset, PatchStore  # noqa: E402
from src.eval.metrics import StrataAccumulator, metrics_from_cm  # noqa: E402
from src.train.losses import CEDiceLoss, class_weights_inv_sqrt  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402
from src.utils.seed import seed_worker  # noqa: E402


def build_model(cfg: dict, in_ch: int, pretrained: bool = True):
    import segmentation_models_pytorch as smp
    t = cfg["train"]
    return smp.Unet(encoder_name=t["encoder"], encoder_weights=t["encoder_weights"] if pretrained else None,
                    in_channels=in_ch, classes=3)


def training_aois(events_csv: Path, n: int | None) -> list[str]:
    """All ready TRAIN AOIs, or the first n in a storm-interleaved order (one per storm first)."""
    ev = pd.read_csv(events_csv, dtype=str).fillna("")
    ev = ev[(ev.status == "ready") & (ev.proposed_split == "train") & (ev.label_file != "")]
    by_storm = [sorted(g.aoi_id) for _, g in sorted(ev.groupby("storm_group"))]
    order = [a for i in range(max(map(len, by_storm))) for s in by_storm if i < len(s) for a in [s[i]]]
    return order if n is None else order[:n]


def run_name(input_set: str, seed: int, n_aoi: int | None) -> str:
    return f"unet_{input_set}_s{seed}_aoi{'all' if n_aoi is None else n_aoi}"


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> tuple[float, dict]:
    model.eval()
    acc, losses = StrataAccumulator(), []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        losses.append(loss_fn(logits.float(), y).item())
        acc.update(y.cpu().numpy(), logits.argmax(1).cpu().numpy().astype(np.uint8))
    return float(np.mean(losses)), metrics_from_cm(acc.cms[("all", "all")])


def find_stats(cfg) -> Path:
    for p in (ROOT / cfg["paths"]["outputs"] / "norm_stats.json",
              Path(cfg["project"]["drive_root"]) / "outputs" / "norm_stats.json"):
        if p.exists():
            return p
    raise FileNotFoundError("norm_stats.json not found: run scripts/04_make_patches.py (and copy outputs to Drive)")


def train_one(cfg, input_set: str, seed: int, n_aoi: int | None, patches_root: Path, runs_root: Path,
              ckpt_root: Path, epochs: int | None = None, max_steps: int | None = None, pretrained: bool = True,
              stats_path: Path | None = None, aois_override: list[str] | None = None) -> dict:
    t = cfg["train"]
    name = run_name(input_set, seed, n_aoi)
    rdir, cdir = runs_root / name, ckpt_root / name
    rdir.mkdir(parents=True, exist_ok=True); cdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "result.json").exists():
        print(f"[skip] {name} already finished"); return json.loads((rdir / "result.json").read_text())

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels = cfg["input_sets"][input_set]
    stats = json.loads((stats_path or find_stats(cfg)).read_text())
    aois = aois_override or training_aois(ROOT / cfg["paths"]["events_csv"], n_aoi)
    tr = PatchStore(patches_root, "train", aoi_ids=aois)
    va = PatchStore(patches_root, "val")
    ex, bands = cfg["export"], cfg["export"]["bands"]
    aug = {"p_noise": 0.8, "sigma_db": 0.5, "looks": 5.0}
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = torch.utils.data.DataLoader(PatchDataset(tr, bands, ex, channels, stats, aug), batch_size=t["batch_size"],
                                        shuffle=True, num_workers=2, worker_init_fn=seed_worker, generator=g,
                                        pin_memory=device.type == "cuda", drop_last=len(tr) > t["batch_size"])
    dl_va = torch.utils.data.DataLoader(PatchDataset(va, bands, ex, channels, stats, None), batch_size=t["batch_size"],
                                        shuffle=False, num_workers=2, pin_memory=device.type == "cuda")

    model = build_model(cfg, len(channels), pretrained).to(device)
    cw = class_weights_inv_sqrt(tr.Y)
    loss_fn = CEDiceLoss(cw, t["loss"]["ce_weight"], t["loss"]["dice_weight"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    n_ep = epochs or t["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start, best, best_ep, hist = 0, -1.0, -1, []
    if (cdir / "last.pt").exists():                                # resume after a disconnect
        ck = torch.load(cdir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"]
        print(f"[resume] {name} from epoch {start}")

    meta = {"run": name, "input_set": input_set, "channels": channels, "seed": seed, "n_train_aoi": len(aois),
            "train": tr.summary(), "val": va.summary(), "class_weights": cw.tolist(), "epochs_max": n_ep,
            "device": str(device), "augment": aug, "encoder": t["encoder"], "pretrained": pretrained}
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"== {name} | {device} | train {len(tr)} patches from {aois} | val {len(va)} patches")

    patience = t["early_stopping_patience"]
    for ep in range(start, n_ep):
        model.train()
        t0, tl, steps = time.time(), [], 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl.append(loss.item()); steps += 1
            if max_steps and steps >= max_steps:
                break
        sched.step()
        vl, vm = evaluate(model, dl_va, loss_fn, device)
        row = {"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vl, "val_iou_flood": vm["iou_flood"],
               "val_f1_flood": vm["f1_flood"], "val_miou": vm["miou"], "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        hist.append(row)
        score = np.nan_to_num(vm["iou_flood"])
        if score > best:
            best, best_ep = score, ep
            torch.save({"model": model.state_dict(), "channels": channels, "epoch": ep, "meta": meta}, cdir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "best_ep": best_ep, "hist": hist}, cdir / "last.pt")
        pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
        print(f"  ep {ep:02d} train {row['train_loss']:.4f} val {vl:.4f} IoU_flood {vm['iou_flood']:.3f} "
              f"mIoU {vm['miou']:.3f} ({row['sec']:.0f}s){' *' if best_ep == ep else ''}")
        if ep - best_ep >= patience:
            print(f"  early stop (no val flood-IoU gain for {patience} epochs)")
            break

    res = {**meta, "best_epoch": best_ep, "best_val_iou_flood": best, "epochs_run": len(hist)}
    (rdir / "result.json").write_text(json.dumps(res, indent=2))
    (cdir / "last.pt").unlink(missing_ok=True)                    # keep only best.pt (Drive space)
    return res


def plan(stage: int, best_set: str | None, cfg: dict) -> list[tuple[str, int, int | None]]:
    seeds = cfg["train"]["seeds"]
    if stage == 1:
        return [(s, seeds[0], None) for s in ["A", "B", "C", "D", "E"]]
    if not best_set:
        raise SystemExit("--best-set is required for stages 2 and 3 (choose it from stage-1 VAL results)")
    if stage == 2:
        return [(best_set, s, None) for s in seeds[1:]]
    if stage == 3:
        return [(best_set, seeds[0], n) for n in cfg["train"]["learning_curve_n_aoi"] if n < len(training_aois(ROOT / cfg["paths"]["events_csv"], None))]
    raise SystemExit("stage must be 1, 2 or 3")


def main(argv=None, patches_root: Path | None = None, runs_root: Path | None = None, ckpt_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list("ABCDE"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-train-aoi", type=int, default=None)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3])
    ap.add_argument("--best-set", choices=list("ABCDE"))
    ap.add_argument("--plan", action="store_true", help="print the runs of all stages and exit")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="testing: cap steps per epoch")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = Path(cfg["project"]["drive_root"])
    patches_root = patches_root or drive / "data" / "patches"
    runs_root = runs_root or drive / "outputs" / "runs"
    ckpt_root = ckpt_root or drive / "checkpoints"

    if args.plan:
        aois = training_aois(ROOT / cfg["paths"]["events_csv"], None)
        print("training AOIs (storm-interleaved order):", aois)
        for st in (1, 2, 3):
            for r in plan(st, args.best_set or "<best>", cfg) if st > 1 else plan(st, None, cfg):
                print(f"stage {st}: {run_name(*r)}" + (f"  AOIs={training_aois(ROOT / cfg['paths']['events_csv'], r[2])}" if r[2] else ""))
        return 0
    runs = plan(args.stage, args.best_set, cfg) if args.stage else [(args.set, args.seed or cfg["train"]["seeds"][0], args.n_train_aoi)]
    if runs[0][0] is None:
        raise SystemExit("give --set or --stage")
    for s, sd, n in runs:
        train_one(cfg, s, sd, n, patches_root, runs_root, ckpt_root, args.epochs, args.max_steps, not args.no_pretrained)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
