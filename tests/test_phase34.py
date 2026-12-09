"""End-to-end test of Phase 3 (patches) and Phase 4 (baselines) on synthetic windows."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import confusion, metrics_from_cm, to_binary  # noqa: E402
from src.utils import load_config  # noqa: E402

BANDS = load_config()["export"]["bands"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _window(stacks: Path, name: str, seed: int, size: int = 512):
    rng = np.random.default_rng(seed)
    b = {n: i for i, n in enumerate(BANDS)}
    y = np.zeros((size, size), np.uint8)
    y[:, :60] = 1                                         # permanent river strip
    yy, xx = np.mgrid[:size, :size]
    y[((yy - 300) ** 2 + (xx - 300) ** 2) < 120 ** 2] = 2  # flood blob
    y[:4, :] = 255                                        # a little ignore
    x = np.zeros((len(BANDS), size, size), np.int16)
    land, water = -800, -2000
    x[b["post_VV"]] = np.where(y >= 1, water, land) + rng.normal(0, 150, (size, size))
    x[b["post_VH"]] = x[b["post_VV"]] - 700
    x[b["pre_VV"]] = np.where(y == 1, water, land) + rng.normal(0, 150, (size, size))
    x[b["pre_VH"]] = x[b["pre_VV"]] - 700
    x[b["jrc_occurrence"]] = np.where(y == 1, 95, 0)
    x[b["dem"]], x[b["hand"]], x[b["slope"]] = 20, 30, 100
    x[b["worldcover"]] = np.where(xx > 400, 50, 40)
    x[b["n_pre_dry"]] = np.where(yy > 450, 0, 2)
    prof = dict(driver="GTiff", height=size, width=size, crs="EPSG:32647", transform=from_origin(600000, 1600000, 10, 10))
    with rasterio.open(stacks / f"{name}.tif", "w", count=len(BANDS), dtype="int16", **prof) as d:
        d.write(x)
    with rasterio.open(stacks / f"{name}_label.tif", "w", count=1, dtype="uint8", nodata=255, **prof) as d:
        d.write(y, 1)


def test_metrics_basic():
    t = np.array([0, 0, 1, 2, 2, 255]); p = np.array([0, 2, 1, 2, 0, 1])
    cm = confusion(t, p)
    assert cm.sum() == 5 and cm[2, 2] == 1 and cm[0, 2] == 1
    m = metrics_from_cm(cm)
    assert abs(m["iou_flood"] - 1 / 3) < 1e-9
    assert to_binary(cm).tolist() == [[2, 1], [1, 1]]


def test_patches_and_baselines_end_to_end(tmp_path):
    stacks, out = tmp_path / "stacks", tmp_path / "out"
    stacks.mkdir(); out.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "val", "test"]):
        name = f"A{i}_w00"
        _window(stacks, name, seed=i)
        rows.append({"name": name, "aoi_id": f"A{i}", "storm_group": f"S{i}", "split": split,
                     "label_quality": "analyst_unosat", "kind": "flood"})
    pd.DataFrame(rows).to_csv(out / "phase2_manifest.csv", index=False)

    mp = _load("04_make_patches")
    assert mp.main(stacks=stacks, patches_root=tmp_path / "patches", out=out, fig_dir=tmp_path / "fig") == 0
    z = np.load(next((tmp_path / "patches" / "val").glob("*.npz")))
    assert z["X"].shape[1:] == (len(BANDS), 256, 256) and z["Y"].shape[1:] == (256, 256)
    assert len(z["X"]) == 4                                           # val keeps every valid patch
    stats = json.loads((out / "norm_stats.json").read_text())
    assert abs(stats["diff_VV"]["mean"]) < 5 and stats["post_VV"]["std"] > 0
    assert (tmp_path / "fig" / "phase3_backscatter_by_class.png").exists()

    bl = _load("05_baselines")
    assert bl.main(["--max-per-class", "4000"], patches_root=tmp_path / "patches",
                   out_dir=out / "baselines", ckpt_dir=tmp_path / "ckpt") == 0
    df = pd.read_csv(out / "baselines" / "metrics_long.csv")
    a = df[(df.stratum == "all") & (df.split == "test")].set_index("method")
    assert a.loc["change", "iou_flood"] > 0.9                        # separable synthetic data
    assert a.loc["rf", "iou_flood"] > 0.9
    assert a.loc["otsu_global", "recall_flood"] > 0.9                 # water detected, permanent from JRC
    assert {"aoi", "label_quality", "landcover", "pre_image"} <= set(df.stratum)
