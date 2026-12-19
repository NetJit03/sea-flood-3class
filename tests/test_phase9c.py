"""Phase 9c: Lovasz loss, gain augmentation, folds, curriculum, threshold, and a CV smoke run."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.cv import (N_BINS, assign_folds, cm_at_threshold, curriculum_weights, joint_hist,  # noqa: E402
                          pick_threshold, predict_with_threshold)
from src.utils import load_config  # noqa: E402


def _load(name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_assign_folds_one_group_per_fold_and_balanced():
    g = pd.DataFrame({"cv_group": list("ABCDEFGHIJ"), "n_patches": [36, 30, 24, 20, 18, 12, 10, 10, 10, 10]})
    f = assign_folds(g, 10)
    assert sorted(f.values()) == list(range(10))
    g2 = pd.DataFrame({"cv_group": list("ABCDE"), "n_patches": [10, 9, 5, 4, 1]})
    f2 = assign_folds(g2, 2)
    load = [sum(g2.n_patches[g2.cv_group == k].iloc[0] for k in f2 if f2[k] == i) for i in (0, 1)]
    assert abs(load[0] - load[1]) <= 3
    with pytest.raises(ValueError):
        assign_folds(g2, 6)


def test_curriculum_weights_mix_hard_examples():
    diff = pd.Series({"w1": 0.1, "w2": 0.2, "w3": 0.8, "w4": 0.9})
    win = np.array(["w1"] * 3 + ["w2"] * 1 + ["w3"] * 2 + ["w4"] * 2)
    w = curriculum_weights(win, diff, epoch=0, n_warm=8, hard_share=0.2)
    easy = np.isin(win, ["w1", "w2"])
    assert abs(w[easy].sum() - 0.8) < 1e-9 and abs(w[~easy].sum() - 0.2) < 1e-9
    assert (curriculum_weights(win, diff, epoch=8, n_warm=8) == 1).all()


def test_joint_hist_rebuilds_confusion_at_any_threshold():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=(2, 32, 32)).transpose(0, 3, 1, 2)
    y = rng.integers(0, 3, (2, 32, 32)).astype(np.uint8); y[0, :2] = 255
    h = joint_hist(p, y)
    assert h.sum() == (y != 255).sum()
    for t in (0.1, 0.35, 0.5, 0.9):
        pred = predict_with_threshold(p, t)
        m = y != 255
        cm = np.bincount(y[m].astype(int) * 3 + pred[m], minlength=9).reshape(3, 3)
        assert (cm == cm_at_threshold(h, t)).all()


def test_f2_threshold_prefers_recall():
    h = np.zeros((3, N_BINS, 2), np.int64)
    h[2, 6:, 0] = 100                 # flood pixels mostly at p >= 0.30
    h[2, 3:6, 0] = 30
    h[0, :8, 0] = 400                 # non-flood mostly below 0.40
    h[0, 8:, 0] = 5
    t = pick_threshold(h, beta=2.0)
    assert t <= 0.3


def test_lovasz_and_gain():
    torch = pytest.importorskip("torch")
    from src.data.features import s1_gain
    from src.train.losses import CELovaszLoss, lovasz_softmax
    y = torch.tensor([[[0, 2], [255, 1]]])
    good = torch.full((1, 3, 2, 2), -10.0)
    good[0, 0, 0, 0] = good[0, 2, 0, 1] = good[0, 1, 1, 1] = 10
    bad = -good
    assert lovasz_softmax(good, y).item() < 0.01 < lovasz_softmax(bad, y).item()
    assert CELovaszLoss(torch.ones(3))(good, y).item() < 0.05
    d = {k: np.zeros((4, 4), np.float32) for k in ("post_VV", "post_VH", "pre_VV", "pre_VH", "diff_VV", "diff_VH")}
    g = s1_gain(d, np.random.default_rng(1))
    assert np.allclose(g["diff_VV"], g["post_VV"] - g["pre_VV"]) and np.ptp(g["post_VV"]) == 0


def test_cv_smoke_folds_train_summary_final(tmp_path, monkeypatch):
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
    f = pd.read_csv(outputs / "cv_v2_folds.csv")
    assert set(f.fold) == {0, 1} and f.cv_group.nunique() == 4
    pd.DataFrame({"name": ["A2_w00"]}).to_csv(outputs / "visual_check_exclude.csv", index=False)
    common = ["--set", "C", "--epochs", "2", "--max-steps", "1", "--no-pretrained"]
    assert cv.main(["train", *common], drive=drive, outputs=outputs) == 0
    rd = drive / "outputs" / "runs_v2"
    meta = json.loads((rd / "cv_C_s42_f0" / "meta.json").read_text())
    assert "A2" not in meta["train_aois"] + meta["val_aois"]          # excluded window gone
    assert (rd / "cv_C_s42_f0" / "oof_hist.npz").exists() and (rd / "cv_C_s42_f0" / "norm_stats.json").exists()
    hist = pd.read_csv(rd / "cv_C_s42_f0" / "history.csv")
    assert {"train_loss", "val_loss", "val_f2", "val_recall_flood_t050", "val_iou_permanent_t050"} <= set(hist.columns)
    assert cv.main(["summary"], drive=drive, outputs=outputs) == 0
    s = pd.read_csv(outputs / "cv_v2_summary.csv")
    assert set(s.rule) == {"0.50", "cv_f2"} and (outputs / "cv_v2_per_aoi.csv").exists()
    assert cv.main(["final", *common[:2], "--max-steps", "1", "--no-pretrained"], drive=drive, outputs=outputs) == 0
    lock = json.loads((rd / "final_C_s42" / "LOCK.json").read_text())
    assert 0 < lock["threshold_flood"] < 1 and lock["n_folds"] == 2
    with pytest.raises(SystemExit):                                    # only pre-registered seeds
        cv.main(["final", "--set", "C", "--seed", "7", "--max-steps", "1", "--no-pretrained"], drive=drive, outputs=outputs)
    # test opening: refused until all final seeds are locked
    t13 = _load("13_test_v2")
    with pytest.raises(SystemExit):
        t13.main(["--set", "C"], drive=drive, outputs=outputs)
    for sd in map(str, cv.FINAL_SEEDS[1:]):
        assert cv.main(["final", "--set", "C", "--seed", sd, "--max-steps", "1", "--no-pretrained"],
                       drive=drive, outputs=outputs) == 0
    t34._window(stacks, "T9_w00", seed=9)
    pd.DataFrame([{"name": "T9_w00", "aoi_id": "T9", "storm_group": "S9", "split": "test",
                   "label_quality": "analyst_philsa", "kind": "eval"}]).to_csv(outputs / "phase2_v2test_manifest.csv", index=False)
    assert _load("04_make_patches").main(stacks=stacks, patches_root=drive / "data" / "patches_v2test", out=outputs,
                                         fig_dir=tmp_path / "f", tag="_v2test") == 0
    assert t13.main(["--set", "C"], drive=drive, outputs=outputs) == 0
    summ = pd.read_csv(outputs / "test_v2_C_summary.csv", index_col=0)
    assert {"flood_iou_mean", "flood_iou_std", "flood_f2_mean"} <= set(summ.columns)
    assert set(pd.read_csv(outputs / "test_v2_C_per_seed.csv").seed) == set(cv.FINAL_SEEDS)
    assert (outputs / "test_v2_C_strata.csv").exists() and (outputs / "test_v2_C_hists.npz").exists()
    assert t13.main(["--set", "C"], drive=drive, outputs=outputs) == 0          # same locks: allowed
    lk = rd / "final_C_s2026" / "LOCK.json"
    d = json.loads(lk.read_text()); d["epochs"] += 1; lk.write_text(json.dumps(d))
    with pytest.raises(SystemExit):                                        # changed lock: refused
        t13.main(["--set", "C"], drive=drive, outputs=outputs)
    # baselines under the same protocol (CPU)
    b14 = _load("14_baselines_v2")
    assert b14.main(["cv", "--per-patch", "20"], drive=drive, outputs=outputs) == 0
    bcv = pd.read_csv(outputs / "baselines_v2_cv.csv")
    rf_t = {"rf_t", "rf_B_t", "rf_D_t"}
    assert set(bcv[bcv.key == "all"].method) == set(b14.ALL) | rf_t
    thr = json.loads((outputs / "baselines_v2_rf_thresholds.json").read_text())
    assert set(thr) == {"rf", "rf_B", "rf_D"} and all(0 < v < 1 for v in thr.values())
    assert b14.main(["cv", "--per-patch", "20", "--methods", "rf_B"], drive=drive, outputs=outputs) == 0   # merge, not overwrite
    assert set(pd.read_csv(outputs / "baselines_v2_cv.csv").query("key == 'all'").method) == set(b14.ALL) | rf_t
    # another seed: separate files, then the seed summary; its test needs its own CV thresholds
    with pytest.raises(SystemExit):
        b14.main(["test", "--per-patch", "20", "--methods", "rf_D", "--seed", "1337"], drive=drive, outputs=outputs)
    assert b14.main(["cv", "--per-patch", "20", "--methods", "rf_D", "--seed", "1337"], drive=drive, outputs=outputs) == 0
    assert (outputs / "baselines_v2_cv_s1337.csv").exists() and (outputs / "baselines_v2_rf_thresholds_s1337.json").exists()
    assert b14.main(["seeds"], drive=drive, outputs=outputs) == 0
    sd = pd.read_csv(outputs / "baselines_v2_cv_seeds.csv", index_col=0)
    assert sd.loc["rf_D", "n_seeds"] == 2 and sd.loc["rf_D_t", "n_seeds"] == 2 and sd.loc["rf", "n_seeds"] == 1
    assert b14.main(["test", "--per-patch", "20"], drive=drive, outputs=outputs) == 0
    assert (outputs / "baselines_v2_params.json").exists() and (outputs / "baselines_v2_test.csv").exists()
    tt = pd.read_csv(outputs / "baselines_v2_test.csv")
    assert set(tt[tt.key == "all"].method) == set(b14.ALL) | rf_t
    assert b14.main(["test", "--per-patch", "20", "--methods", "rf_D", "--seed", "1337"], drive=drive, outputs=outputs) == 0
    assert b14.main(["seeds"], drive=drive, outputs=outputs) == 0
    assert pd.read_csv(outputs / "baselines_v2_test_seeds.csv", index_col=0).loc["rf_D_t", "n_seeds"] == 2
    assert b14.main(["test", "--per-patch", "20"], drive=drive, outputs=outputs) == 0      # same fit: allowed
    lp = outputs / "baselines_v2_params.json"
    d = json.loads(lp.read_text()); d["change_t_diff_db"] = 99; lp.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        b14.main(["test", "--per-patch", "20"], drive=drive, outputs=outputs)


def test_config_v2_block():
    cfg = load_config()
    assert cfg["cv"]["k"] == 10 and cfg["train_v2"]["loss"] == "ce_lovasz" and cfg["train_v2"]["f_beta"] == 2.0


def test_check_manifest_against_stacks(tmp_path):
    pytest.importorskip("rasterio")
    t34 = _load("test_phase34", "tests")
    st = tmp_path / "stacks"; st.mkdir()
    t34._window(st, "A_w00", seed=1)          # origin 600000, 1600000 (see helper)
    t34._window(st, "A_w01", seed=2)
    m = pd.DataFrame({"name": ["A_w00", "A_w01", "B_w00"], "aoi_id": ["A", "A", "B"],
                      "xmin": [600000, 600000, 0], "ymax": [1600000, 1600000, 0]})
    m.to_csv(tmp_path / "phase2_x_manifest.csv", index=False)
    chk = _load("03c_check_manifest")
    assert chk.main(["--tag", "_x"], stacks=st, outputs=tmp_path) == 0      # B_w00 not exported yet: fine
    m.loc[1, "xmin"] = 650000
    m.to_csv(tmp_path / "phase2_x_manifest.csv", index=False)
    assert chk.main(["--tag", "_x"], stacks=st, outputs=tmp_path) == 1      # bounds differ
    m.iloc[:1].to_csv(tmp_path / "phase2_x_manifest.csv", index=False)
    m.loc[1, "xmin"] = 600000
    assert chk.main(["--tag", "_x"], stacks=st, outputs=tmp_path) == 1      # A_w01 on Drive but not in manifest
