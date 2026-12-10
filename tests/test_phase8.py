"""Phase 8: diagnostics on synthetic windows (flood blob = dark + darkened, so the signature share is ~1)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_lc_group_and_weighted_quantiles():
    dg = _load("d09", ROOT / "scripts" / "09_diagnostics.py")
    g = dg.lc_group(np.array([10, 95, 40, 20, 90, 50, 80, 60]))
    assert [dg.LC_NAMES[i] for i in g] == ["tree/mangrove", "tree/mangrove", "cropland", "grass/shrub/wetland",
                                           "grass/shrub/wetland", "built-up", "open water", "other"]
    q = dg.w_quantiles(np.array([0.0, 10.0]), np.array([1.0, 3.0]), [0.5])
    assert 5 < q[0] <= 10                                             # weight pulls the median up


def test_diagnostics_end_to_end(tmp_path):
    t34 = _load("t34", ROOT / "tests" / "test_phase34.py")
    stacks, out = tmp_path / "stacks", tmp_path / "out"
    stacks.mkdir(); out.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "val", "test"]):
        name = f"A{i}_w00"; t34._window(stacks, name, seed=i)
        rows.append({"name": name, "aoi_id": f"A{i}", "storm_group": f"S{i}", "split": split,
                     "label_quality": "analyst_unosat", "kind": "flood"})
    pd.DataFrame(rows).to_csv(out / "phase2_manifest.csv", index=False)
    assert _load("p04", ROOT / "scripts" / "04_make_patches.py").main(
        stacks=stacks, patches_root=tmp_path / "p", out=out, fig_dir=tmp_path / "f") == 0
    tr = _load("p06", ROOT / "scripts" / "06_train_unet.py")
    tr.train_one(load_config(), "B", 42, None, patches_root=tmp_path / "p", runs_root=tmp_path / "runs",
                 ckpt_root=tmp_path / "ck", epochs=1, max_steps=1, pretrained=False,
                 stats_path=out / "norm_stats.json", aois_override=["A0", "A1"])

    dg = _load("d09", ROOT / "scripts" / "09_diagnostics.py")
    kw = dict(patches_root=tmp_path / "p", ckpt_root=tmp_path / "ck", out_dir=tmp_path / "diag",
              fig_dir=tmp_path / "fig", stats_path=out / "norm_stats.json",
              params={"change_t_diff_db": -1.5, "change_t_water_db": -14})
    assert dg.main(["--runs", "unet_B_s42_aoiall", "missing_run", "--include-test", "--n-sample", "2000"], **kw) == 0

    fit = pd.read_csv(tmp_path / "diag" / "model_fit.csv")
    assert set(fit.split) == {"train", "val"} and set(fit.run) == {"unet_B_s42_aoiall"}   # never predicts test
    a = pd.read_csv(tmp_path / "diag" / "label_sar_agreement.csv")
    f = a[(a.label_class == "flood") & (a.landcover == "all") & (a.aoi == "ALL")]
    assert set(f.split) == {"train", "val", "test"} and (f.frac_dark_and_darkened > 0.97).all()
    o = a[(a.label_class == "other") & (a.landcover == "all") & (a.aoi == "ALL")]
    assert (o.frac_dark < 0.05).all()
    orc = pd.read_csv(tmp_path / "diag" / "oracle_rules.csv")
    assert (orc.oracle_iou > 0.9).all() and (orc.train_rule_iou > 0.9).all() and (orc.auc_minus_diffVV > 0.95).all()
    assert (tmp_path / "fig" / "phase8_label_sar.png").exists() and (tmp_path / "fig" / "phase8_diffvv_hist.png").exists()
    assert len(pd.read_csv(tmp_path / "diag" / "feature_quantiles.csv"))
