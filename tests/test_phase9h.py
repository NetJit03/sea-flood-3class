"""Phase 9h: DeepLabV3+ under the same protocol (CV, final, test) next to the U-Net (DESIGN row 52)."""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _setup(tmp_path, monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("segmentation_models_pytorch")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    t34 = _load("test_phase34", "tests")
    drive, outputs, stacks = tmp_path / "drive", tmp_path / "out", tmp_path / "stacks"
    for d in (outputs, stacks):
        d.mkdir(parents=True)
    names = {"v1": [("A0", "train"), ("A1", "val"), ("A2", "test")], "pool": [("A3", "pool")]}
    for tag, rows in (("", names["v1"]), ("_v2pool", names["pool"])):
        man = []
        for i, (a, split) in enumerate(rows):
            nm = f"{a}_w00"; t34._window(stacks, nm, seed=int(a[1:]))
            man.append({"name": nm, "aoi_id": a, "storm_group": f"S{a}", "split": split,
                        "label_quality": "analyst_unosat", "kind": "flood"})
        pd.DataFrame(man).to_csv(outputs / f"phase2{tag}_manifest.csv", index=False)
        root = drive / "data" / ("patches" + tag)
        assert _load("04_make_patches").main(stacks=stacks, patches_root=root, out=outputs,
                                             fig_dir=tmp_path / "f", tag=tag) == 0
    # window centres far apart -> 4 groups
    lon = {"A0": 100.0, "A1": 101.0, "A2": 102.0, "A3": 103.0}
    w = gpd.GeoDataFrame({"aoi_id": list(lon), "name": [f"{a}_w00" for a in lon]},
                         geometry=[box(x, 10, x + 0.1, 10.1) for x in lon.values()], crs=4326)
    w.iloc[:3].to_file(outputs / "phase2_windows.geojson", driver="GeoJSON")
    w.iloc[3:].to_file(outputs / "phase2_v2pool_windows.geojson", driver="GeoJSON")
    ev = pd.DataFrame({"aoi_id": list(lon), "status": "ready", "split_v2": "pool",
                       "approx_lon": list(lon.values()), "approx_lat": 10.05})
    cv = _load("12_cv_v2")
    monkeypatch.setattr(cv, "load_events_v2", lambda p: ev)
    assert cv.main(["folds", "--k", "2"], drive=drive, outputs=outputs) == 0
    return cv, drive, outputs


def test_build_model_archs():
    pytest.importorskip("segmentation_models_pytorch"); torch = pytest.importorskip("torch")
    cv = _load("12_cv_v2")
    from src.utils import load_config
    cfg = load_config()
    for arch in ("unet", "deeplabv3plus"):
        cfg["train"]["model"] = arch
        m = cv.build_model(cfg, 9, pretrained=False).eval()
        with torch.no_grad():
            assert m(torch.zeros(1, 9, 256, 256)).shape == (1, 3, 256, 256)


def test_deeplab_cv_final_test(tmp_path, monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("segmentation_models_pytorch")
    cv, drive, outputs = _setup(tmp_path, monkeypatch)
    fast = ["--max-steps", "1", "--no-pretrained"]
    rd = drive / "outputs" / "runs_v2"
    assert cv.main(["train", "--set", "C", "--epochs", "2", *fast], drive=drive, outputs=outputs) == 0
    assert cv.main(["train", "--set", "C", "--arch", "deeplabv3plus", "--epochs", "2", *fast], drive=drive, outputs=outputs) == 0
    assert (rd / "cv_C_dlv3p_s42_f0" / "result.json").exists()
    assert json.loads((rd / "cv_C_dlv3p_s42_f0" / "meta.json").read_text())["arch"] == "deeplabv3plus"
    assert cv.main(["summary"], drive=drive, outputs=outputs) == 0
    s = pd.read_csv(outputs / "cv_v2_summary.csv")
    assert set(s.arch) == {"unet", "deeplabv3plus"} and (s.n_folds_done == 2).all()
    for sd in cv.FINAL_SEEDS:
        assert cv.main(["final", "--set", "C", "--arch", "deeplabv3plus", "--seed", str(sd), *fast],
                       drive=drive, outputs=outputs) == 0
    lock = json.loads((rd / "final_C_dlv3p_s42" / "LOCK.json").read_text())
    assert lock["arch"] == "deeplabv3plus" and lock["tuning_winner"] == "untuned" and lock["n_folds"] == 2
    assert len(pd.read_csv(outputs / "cv_v2_summary.csv")) == 4          # final does not overwrite the summary
    t34 = _load("test_phase34", "tests")
    stacks = tmp_path / "stacks"
    t34._window(stacks, "T9_w00", seed=9)
    pd.DataFrame([{"name": "T9_w00", "aoi_id": "T9", "storm_group": "S9", "split": "test",
                   "label_quality": "analyst_philsa", "kind": "eval"}]).to_csv(outputs / "phase2_v2test_manifest.csv", index=False)
    assert _load("04_make_patches").main(stacks=stacks, patches_root=drive / "data" / "patches_v2test", out=outputs,
                                         fig_dir=tmp_path / "f", tag="_v2test") == 0
    t13 = _load("13_test_v2")
    with pytest.raises(SystemExit):                                      # U-Net finals missing: refused
        t13.main(["--set", "C"], drive=drive, outputs=outputs)
    assert t13.main(["--set", "C", "--arch", "deeplabv3plus"], drive=drive, outputs=outputs) == 0
    assert (outputs / "test_v2_C_dlv3p_summary.csv").exists()
    rec = json.loads((outputs / "test_v2_opened.json").read_text())
    assert "C_dlv3p" in rec and "C" not in rec
