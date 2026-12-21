"""Phase 9k: XAI script on synthetic data (permutation importance, occlusion, IG, sanity, deletion)."""
import importlib.util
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


def test_xai_smoke(tmp_path, monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("segmentation_models_pytorch"); pytest.importorskip("scipy")
    cv, drive, outputs = _load("test_phase9h", "tests")._setup(tmp_path, monkeypatch)
    fast = ["--max-steps", "1", "--no-pretrained"]
    assert cv.main(["train", "--set", "D", "--epochs", "1", *fast], drive=drive, outputs=outputs) == 0
    assert cv.main(["final", "--set", "D", "--seed", "42", *fast], drive=drive, outputs=outputs) == 0
    t34 = _load("test_phase34", "tests")
    stacks = tmp_path / "stacks"
    for k in (8, 9):
        t34._window(stacks, f"T{k}_w00", seed=k)
    pd.DataFrame([{"name": f"T{k}_w00", "aoi_id": f"T{k}", "storm_group": "S9", "split": "test",
                   "label_quality": "analyst_philsa", "kind": "eval"} for k in (8, 9)]).to_csv(
        outputs / "phase2_v2test_manifest.csv", index=False)
    assert _load("04_make_patches").main(stacks=stacks, patches_root=drive / "data" / "patches_v2test", out=outputs,
                                         fig_dir=tmp_path / "f", tag="_v2test") == 0
    pytest.importorskip("shap"); pytest.importorskip("sklearn")
    import json
    (outputs / "baselines_v2_rf_thresholds.json").write_text(json.dumps({"rf_D": 0.3}))
    x = _load("17_xai")
    assert x.main(["--seeds", "42", "--repeats", "1", "--rf", "--shap-pixels", "60", "--shap-stride", "64"],
                  drive=drive, outputs=outputs) == 0
    rep = outputs / "report" / "xai"
    for f in ("tab_permutation_importance.csv", "fig_permutation_importance.png", "tab_xai_cases.csv", "tab_deletion.csv",
              "tab_ig_channel_share.csv", "fig_xai_cases.png"):
        assert (rep / f).exists(), f
    pi = pd.read_csv(rep / "tab_permutation_importance_runs.csv")
    assert set(pi.group) == {"post", "pre", "terrain"} and set(pi.model) == {"unet", "rf_D"}
    for f in ("tab_rf_shap_global.csv", "tab_rf_shap_cases.csv", "fig_xai_cases_rf.png", "fig_channel_share_compare.png",
              "fig_rf_shap_global.png"):
        assert (rep / f).exists(), f
    rc = pd.read_csv(rep / "tab_rf_shap_cases.csv")
    assert rc.additivity_max_error.max() < 1e-6                     # exact Shapley values
    assert abs(rc[[c for c in rc if c.startswith("share_")]].sum(axis=1) - 1).max() < 1e-6
    sh = pd.read_csv(rep / "tab_ig_channel_share.csv")
    assert abs(sh[["post", "pre", "diff", "terrain"]].sum(axis=1) - 1).max() < 1e-6
    # second run reuses the CNN permutation rows (no retraining of anything, same numbers)
    assert x.main(["--seeds", "42", "--repeats", "1", "--reuse-perm"], drive=drive, outputs=outputs) == 0
    pi2 = pd.read_csv(rep / "tab_permutation_importance_runs.csv")
    u1, u2 = pi[pi.model == "unet"].reset_index(drop=True), pi2[pi2.model == "unet"].reset_index(drop=True)
    assert len(u1) == len(u2) == 3 and (u1.drop_f2 - u2.drop_f2).abs().max() < 1e-12
    d = pd.read_csv(rep / "tab_deletion.csv")
    assert set(d.method) == {"occlusion", "integrated_gradients", "random"}


def test_rf_pooled_scores_matches_per_patch():
    """Batched RF scoring equals the per-patch rf_proba path of 14_baselines_v2."""
    pytest.importorskip("sklearn")
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from src.utils import load_config
    from src.train.cv import cm_at_threshold, flood_scores, joint_hist
    cfg = load_config()
    x, b14 = _load("17_xai"), _load("14_baselines_v2")
    rng = np.random.default_rng(0)
    nb = len(cfg["export"]["bands"])
    X = rng.integers(-2500, 0, size=(5, nb, 16, 16)).astype(np.int16)
    X[:, 4:] = rng.integers(0, 50, size=(5, nb - 4, 16, 16))
    Y = rng.integers(0, 3, size=(5, 16, 16)).astype(np.uint8)
    chX = cfg["input_sets"]["D"]
    from src.data.features import build_inputs
    F = np.moveaxis(build_inputs(X, cfg["export"]["bands"], cfg["export"], chX), 1, -1).reshape(-1, len(chX))
    rf = RandomForestClassifier(n_estimators=5, random_state=0).fit(np.nan_to_num(F), Y.ravel())

    class S:
        pass
    st = S(); st.X, st.Y = X, Y
    h = sum(joint_hist(b14.rf_proba(st, i, cfg, {"_rf_D": rf}, "rf_D")[None], Y[i:i + 1]) for i in range(5))
    ref = flood_scores(cm_at_threshold(h, 0.3))
    got = x.rf_pooled_scores(rf, chX, cfg, X, Y, 0.3, batch=2)
    assert abs(got["f2"] - ref["f2"]) < 1e-12 and abs(got["iou"] - ref["iou"]) < 1e-12
