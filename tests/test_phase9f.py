"""Phase 9f: tuning with a held-out decision; final honours decision.json (DESIGN row 50)."""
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


def test_phash_and_params():
    t = _load("15_tune")
    assert t.phash(t.DEFAULTS) == t.phash(dict(t.DEFAULTS)) and len(t.phash(t.DEFAULTS)) == 8
    cfg = {"train": {"lr": 1}, "train_v2": {"lovasz_weight": 1, "curriculum_hard_share": 1}}
    c2 = t.apply_params(cfg, {"lr": 5e-4, "lovasz_weight": 0.5, "curriculum_hard_share": 0.3})
    assert c2["train"]["lr"] == 5e-4 and cfg["train"]["lr"] == 1          # deep copy
    assert set(t.TUNE_FOLDS).isdisjoint(t.DECIDE_FOLDS) and sorted(t.TUNE_FOLDS + t.DECIDE_FOLDS) == list(range(10))


def test_tune_cv_decide_final(tmp_path, monkeypatch):
    pytest.importorskip("optuna"); pytest.importorskip("torch"); pytest.importorskip("segmentation_models_pytorch")
    cv, drive, outputs = _setup(tmp_path, monkeypatch)
    fast = ["--max-steps", "1", "--no-pretrained"]
    assert cv.main(["train", "--set", "C", "--epochs", "2", *fast], drive=drive, outputs=outputs) == 0
    t = _load("15_tune")
    common = ["--set", "C", "--tune-folds", "0", "--decide-folds", "1", *fast]
    assert t.main(["tune", *common, "--min-trials", "3", "--until", "2000-01-01 00:00", "--max-epochs", "2"],
                  drive=drive, outputs=outputs) == 0
    assert (outputs / "tune_v2" / "study.db").exists()
    assert t.main(["status", *common], drive=drive, outputs=outputs) == 0
    # resume: running again with the deadline passed and min reached starts nothing new
    assert t.main(["tune", *common, "--min-trials", "3", "--until", "2000-01-01 00:00", "--max-epochs", "2"],
                  drive=drive, outputs=outputs) == 0
    # a later session must not replay the parameters already tried
    assert t.main(["tune", *common, "--min-trials", "5", "--until", "2000-01-01 00:00", "--max-epochs", "2"],
                  drive=drive, outputs=outputs) == 0
    import optuna
    st = optuna.load_study(study_name="tune_v2", storage=f"sqlite:///{outputs / 'tune_v2' / 'study.db'}")
    ps = [t.phash(x.params) for x in st.trials if x.state.name in ("COMPLETE", "PRUNED")]
    assert len(ps) == 5 and len(set(ps)) == 5
    assert t.main(["cv", *common, "--epochs", "2"], drive=drive, outputs=outputs) == 0
    bp = json.loads((outputs / "tune_v2" / "best_params.json").read_text())
    assert {"lr", "lovasz_weight", "curriculum_hard_share", "trial"} <= set(bp)
    assert t.main(["decide", *common], drive=drive, outputs=outputs) == 0
    dec = json.loads((outputs / "tune_v2" / "decision.json").read_text())
    assert dec["winner"] in ("tuned", "default") and dec["set"] == "C" and 0 < dec["threshold_winner"] < 1
    assert cv.main(["final", "--set", "C", "--seed", "42", *fast], drive=drive, outputs=outputs) == 0
    lock = json.loads((drive / "outputs" / "runs_v2" / "final_C_s42" / "LOCK.json").read_text())
    assert lock["tuning_winner"] == dec["winner"] and lock["hyperparameters"] == dec["params_winner"]
    assert lock["threshold_flood"] == dec["threshold_winner"] and lock["epochs"] == dec["epochs_winner"]
