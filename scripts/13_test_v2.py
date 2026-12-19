"""Phase 9d: open the locked v2 TEST once per input set (DESIGN rows 36, 44, 45, 47).

Needs one LOCK.json per pre-registered final seed (12_cv_v2.py final --seed 42 / 1337 / 2026 / 2718 / 3141), all with
the same threshold. Every seed is evaluated; results are reported as mean +- SD over seeds (no picking).
The first run writes outputs/test_v2_opened.json; a later run for the same set is allowed only with the
identical locks (e.g. after a crash) and is refused if anything changed. Nothing here feeds back into
training or the threshold.

  python scripts/13_test_v2.py --set B

Outputs (outputs/): test_v2_{set}_per_seed.csv, _summary.csv (mean, sd), _per_aoi.csv, _per_provider.csv,
_strata.csv (urban = WorldCover 50 vs open), _hists.npz (joint histograms for confusion matrices / ROC).
"""
from __future__ import annotations

import argparse
import hashlib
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
from src.eval.metrics import metrics_from_cm  # noqa: E402
from src.train.cv import N_BINS, cm_at_threshold, flood_scores, joint_hist  # noqa: E402
from src.utils import load_config  # noqa: E402


def _load_cv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cv12", ROOT / "scripts" / "12_cv_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def read_locks(runs_root: Path, input_set: str, seeds: list[int], tag: str = "", arch: str = "unet") -> list[dict]:
    locks = []
    for s in seeds:
        p = runs_root / f"final_{input_set}{tag}_s{s}" / "LOCK.json"
        if not p.exists():
            raise SystemExit(f"missing {p}: train `12_cv_v2.py final --set {input_set} --arch {arch} --seed {s}` first (rows 47, 52)")
        locks.append(json.loads(p.read_text()))
    thr = {l["threshold_flood"] for l in locks}
    if len(thr) != 1:
        raise SystemExit(f"locks disagree on the threshold: {thr}")
    return locks


def check_opened(path: Path, input_set: str, locks: list[dict]) -> None:
    sig = hashlib.sha256(json.dumps(locks, sort_keys=True).encode()).hexdigest()[:16]
    rec = json.loads(path.read_text()) if path.exists() else {}
    if input_set in rec and rec[input_set]["locks_sha"] != sig:
        raise SystemExit(f"the test was already opened for set {input_set} with other locks "
                         f"({rec[input_set]['opened_at']}): refusing (rows 36, 47)")
    if input_set in rec:
        print(f"note: set {input_set} was opened at {rec[input_set]['opened_at']} with the same locks; re-running")
    else:
        rec[input_set] = {"locks_sha": sig, "opened_at": time.strftime("%Y-%m-%d %H:%M"),
                          "seeds": [l["seed"] for l in locks], "threshold": locks[0]["threshold_flood"]}
        path.write_text(json.dumps(rec, indent=2))


@torch.no_grad()
def evaluate(model, store: PatchStore, ds, urban_class: int, wc_band: int, device, batch: int = 16) -> dict:
    """Joint histograms: overall, per AOI, per label provider, urban/open."""
    model.eval()
    H = {"all": np.zeros((3, N_BINS, 2), np.int64)}
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    k = 0
    for x, y in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = model(x.to(device)).float().softmax(1).cpu().numpy()
        y = y.numpy()
        for j in range(len(y)):
            i = ds.idx[k]; k += 1
            pj, yj = p[j:j + 1], y[j:j + 1]
            h = joint_hist(pj, yj)
            m = store.meta[i]
            for key in ("all", f"aoi__{m['aoi_id']}", f"prov__{m.get('label_quality', 'na')}"):
                H[key] = H.get(key, 0) + h
            urban = store.X[i, wc_band] == urban_class
            for name, mask in (("stratum__urban", urban), ("stratum__open", ~urban)):
                ym = np.where(mask[None], yj, 255).astype(yj.dtype)
                H[name] = H.get(name, 0) + joint_hist(pj, ym)
    return H


def scores(h: np.ndarray, t: float) -> dict:
    cm = cm_at_threshold(h, t)
    m = metrics_from_cm(cm)
    return {**{f"flood_{k}": v for k, v in flood_scores(cm).items()}, "iou_permanent": m["iou_permanent"],
            "iou_other": m["iou_other"], "miou": m["miou"], "f1_permanent": m["f1_permanent"],
            "flood_px": int(h[2].sum()), "n_px": int(h.sum())}


def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list("ABCDE"), required=True)
    ap.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus"])
    args = ap.parse_args(argv)
    cfg = load_config()
    cv = _load_cv()
    tag = cv.ARCH_TAG[args.arch]
    cfg["train"]["model"] = args.arch
    drive = drive or Path(cfg["project"]["drive_root"])
    outputs = outputs or ROOT / cfg["paths"]["outputs"]
    runs_root = drive / "outputs" / "runs_v2"
    locks = read_locks(runs_root, args.set, cv.FINAL_SEEDS, tag, args.arch)
    check_opened(outputs / "test_v2_opened.json", args.set + tag, locks)
    t = locks[0]["threshold_flood"]

    store = PatchStore(drive / "data" / "patches_v2test", "test")
    print(f"v2 test: {len(store)} patches, {len(set(store.windows))} windows, {len(set(store.aoi))} AOIs; threshold {t}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bands, ex = cfg["export"]["bands"], cfg["export"]
    wc_band, urban = bands.index("worldcover"), cfg["ancillary"]["worldcover"]["urban_class"]
    rows, per_key, all_h = [], [], {}
    for lk in locks:
        rd = runs_root / lk["run"]
        stats = json.loads((rd / "norm_stats.json").read_text())
        ck = torch.load(lk["checkpoint"], map_location=device, weights_only=False)
        model = cv.build_model(cfg, len(ck["channels"]), pretrained=False).to(device)
        model.load_state_dict(ck["model"])
        ds = PatchDataset(store, bands, ex, ck["channels"], stats, None)
        H = evaluate(model, store, ds, urban, wc_band, device)
        for key, h in H.items():
            all_h[f"s{lk['seed']}__{key}"] = h
            for rule, thr in (("cv_f2", t), ("0.50", 0.5)):
                r = {"set": args.set, "arch": args.arch, "seed": lk["seed"], "key": key, "rule": rule, "threshold": thr, **scores(h, thr)}
                (rows if key == "all" else per_key).append(r)
        print(f"  seed {lk['seed']}: " + ", ".join(f"{k}={v:.3f}" for k, v in scores(H['all'], t).items()
                                                     if k in ("flood_iou", "flood_recall", "flood_precision", "flood_f2", "miou")))
    ps = pd.DataFrame(rows)
    num = [c for c in ps.columns if c not in ("set", "arch", "seed", "key", "rule", "threshold")]
    summ = ps.groupby("rule")[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    pk = pd.DataFrame(per_key)
    agg = pk[pk.rule == "cv_f2"].groupby("key")[["flood_iou", "flood_f1", "flood_precision", "flood_recall", "flood_f2",
                                                  "iou_permanent", "flood_px"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    P = f"test_v2_{args.set}{tag}"
    ps.to_csv(outputs / f"{P}_per_seed.csv", index=False)
    summ.to_csv(outputs / f"{P}_summary.csv")
    for kind in ("aoi", "prov", "stratum"):
        sub = agg[agg.index.str.startswith(kind + "__")].copy()
        sub.index = sub.index.str.split("__").str[1]
        sub.to_csv(outputs / f"{P}_{'per_aoi' if kind == 'aoi' else 'per_provider' if kind == 'prov' else 'strata'}.csv")
    pk.to_csv(outputs / f"{P}_per_key_per_seed.csv", index=False)
    np.savez(outputs / f"{P}_hists.npz", **all_h)
    print("\nmean +- SD over seeds", cv.FINAL_SEEDS)
    print(summ[[c for c in summ.columns if c.split("_")[0] in ("flood", "miou", "iou")]].round(3).T.to_string())
    print(f"\nSaved {P}_*.csv and {P}_hists.npz in {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
