"""Phase 5: losses, dataset and a 2-epoch smoke run of the U-Net training script on synthetic patches."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.losses import CEDiceLoss, class_weights_inv_sqrt, soft_dice_loss  # noqa: E402
from src.utils import load_config  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_losses_ignore_and_weights():
    y = torch.tensor([[[0, 2], [255, 1]]])
    perfect = torch.full((1, 3, 2, 2), -10.0)
    perfect[0, 0, 0, 0] = perfect[0, 2, 0, 1] = perfect[0, 1, 1, 1] = 10
    assert soft_dice_loss(perfect, y).item() < 0.01                    # ignore pixel does not count
    w = class_weights_inv_sqrt(np.array([0] * 100 + [2] * 4))
    assert w[2] > w[0] and abs(w.mean().item() - 1) < 1e-6
    assert CEDiceLoss(w)(perfect, y).item() < 0.05


def test_training_aoi_order_interleaves_storms():
    tr = _load("06_train_unet")
    cfg = load_config()
    aois = tr.training_aois(ROOT / cfg["paths"]["events_csv"], None)
    ev = pd.read_csv(ROOT / cfg["paths"]["events_csv"], dtype=str).fillna("").set_index("aoi_id")
    first_two = {ev.loc[a, "storm_group"] for a in aois[:2]}
    assert len(first_two) == 2                                          # 2-AOI level spans both storms


def test_train_smoke_and_resume(tmp_path):
    t34 = _load_test_helpers()
    stacks, out = tmp_path / "stacks", tmp_path / "out"
    stacks.mkdir(); out.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "val"]):
        name = f"A{i}_w00"; t34._window(stacks, name, seed=i)
        rows.append({"name": name, "aoi_id": f"A{i}", "storm_group": f"S{i}", "split": split,
                     "label_quality": "analyst_unosat", "kind": "flood"})
    pd.DataFrame(rows).to_csv(out / "phase2_manifest.csv", index=False)
    assert _load("04_make_patches").main(stacks=stacks, patches_root=tmp_path / "p", out=out, fig_dir=tmp_path / "f") == 0

    tr = _load("06_train_unet")
    cfg = load_config()
    kw = dict(patches_root=tmp_path / "p", runs_root=tmp_path / "runs", ckpt_root=tmp_path / "ck", epochs=2,
              max_steps=2, pretrained=False, stats_path=out / "norm_stats.json", aois_override=["A0", "A1"])
    res = tr.train_one(cfg, "C", 42, None, **kw)
    assert res["epochs_run"] == 2 and res["n_train_aoi"] == 2
    assert (tmp_path / "ck" / "unet_C_s42_aoiall" / "best.pt").exists()
    h = pd.read_csv(tmp_path / "runs" / "unet_C_s42_aoiall" / "history.csv")
    assert list(h.columns[:3]) == ["epoch", "train_loss", "val_loss"] and len(h) == 2
    assert tr.train_one(cfg, "C", 42, None, **kw)["best_epoch"] == res["best_epoch"]   # finished run is skipped

    ev = _load("07_evaluate")
    assert ev.main(["--n-roc", "5000"], patches_root=tmp_path / "p", runs_root=tmp_path / "runs", ckpt_root=tmp_path / "ck",
                   out_dir=tmp_path / "eval", fig_dir=tmp_path / "fig", stats_path=out / "norm_stats.json") == 0
    m = pd.read_csv(tmp_path / "eval" / "metrics_long.csv")
    assert set(m.jrc_gt_threshold) == {70, 80, 90} and {"aoi", "landcover", "pre_image"} <= set(m.stratum)
    assert (tmp_path / "fig" / "phase6_loss_curves.png").exists()
    assert "auc_flood" in pd.read_csv(tmp_path / "eval" / "roc_auc.csv").columns

    xai = _load("08_xai")
    assert xai.main(["--run", "unet_C_s42_aoiall", "--split", "val", "--cap", "3", "--repeats", "1"],
                    patches_root=tmp_path / "p", ckpt_root=tmp_path / "ck", out_dir=tmp_path / "xai",
                    fig_dir=tmp_path / "fig", stats_path=out / "norm_stats.json") == 0
    imp = pd.read_csv(tmp_path / "xai" / "permutation_importance_unet_C_s42_aoiall.csv")
    assert {"channel", "group"} == set(imp.kind) and len(imp[imp.kind == "channel"]) == 6
    model = tr.build_model(cfg, 6, pretrained=False)
    cam, pred = xai.seg_gradcam(model, torch.randn(2, 6, 256, 256), model.decoder.blocks[1])
    assert cam.shape == (2, 256, 256) and 0 <= cam.min() and cam.max() <= 1 + 1e-6


def test_relabel_for_other_jrc_threshold():
    from src.data.labels import relabel
    y = np.array([[0, 1, 2, 255]], np.uint8)
    poly = np.array([[0, 1, 1, 255]], np.uint8)
    jrc = np.array([[0, 85, 75, 0]], np.float32)
    assert relabel(y, poly, jrc, 90).tolist() == [[0, 2, 2, 255]]     # 85 % no longer permanent -> flood (inside polygon)
    assert relabel(y, poly, jrc, 70).tolist() == [[0, 1, 1, 255]]     # 75 % becomes permanent


def _load_test_helpers():
    spec = importlib.util.spec_from_file_location("t34", ROOT / "tests" / "test_phase34.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m
