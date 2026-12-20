"""Phase 9j: report figures/tables from saved histograms and result files (synthetic inputs)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.cv import cm_at_threshold, joint_hist  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _h(rng, skill=1.5, n=4000):
    y = rng.choice(3, size=(1, n, 1), p=[0.8, 0.05, 0.15])
    logits = rng.normal(size=(1, 3, n, 1)); logits[0, y[0, :, 0], np.arange(n), 0] += skill
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return joint_hist(p, y)


def test_report_figures(tmp_path):
    rng = np.random.default_rng(0)
    drive, out = tmp_path / "drive", tmp_path / "out"
    runs = drive / "outputs" / "runs_v2"; out.mkdir(parents=True)
    cv_aois = ["TH_A", "LA_B", "ID_C"]
    for s in ("B", "D"):
        for tag in ("", "_dlv3p"):
            for k in range(3):
                d = runs / f"cv_{s}{tag}_s42_f{k}"; d.mkdir(parents=True)
                np.savez(d / "oof_hist.npz", all=_h(rng), **{f"aoi__{cv_aois[k]}": _h(rng)})
                pd.DataFrame({"epoch": range(10), "train_loss": np.linspace(1, .3, 10), "val_loss": np.linspace(1, .6, 10),
                              "val_f2": np.linspace(.5, .8, 10)}).to_csv(d / "history.csv", index=False)
    for tag, t in (("", 0.22), ("_dlv3p", 0.20)):
        d = runs / f"final_D{tag}_s42"; d.mkdir(parents=True)
        (d / "LOCK.json").write_text(json.dumps({"threshold_flood": t}))
    taois = {"TH_2026_X": "analyst_gistda", "PH_2026_Y": "analyst_philsa", "VN_2025_Z": "analyst_unosat"}
    pd.DataFrame([{"name": f"{a}_w0", "aoi_id": a, "label_quality": q} for a, q in taois.items()]).to_csv(
        out / "phase2_v2test_manifest.csv", index=False)
    for tag in ("", "_dlv3p"):
        arrs = {}
        for sd in (42, 1337):
            per = {a: _h(rng) for a in taois}
            arrs[f"s{sd}__all"] = sum(per.values())
            for a, q in taois.items():
                arrs[f"s{sd}__aoi__{a}"] = per[a]; arrs[f"s{sd}__prov__{q}"] = per[a]
            arrs[f"s{sd}__stratum__urban"] = _h(rng, n=300); arrs[f"s{sd}__stratum__open"] = arrs[f"s{sd}__all"]
        np.savez(out / f"test_v2_D{tag}_hists.npz", **arrs)
    for sd, methods in ((42, ["rf_D_t", "rf_B_t", "otsu_global", "change"]), (1337, ["rf_D_t", "rf_B_t"])):
        rows = []
        for m in methods:
            per = {a: cm_at_threshold(_h(rng), 0.5) for a in taois}
            keys = {"all": sum(per.values()), **{f"aoi__{a}": c for a, c in per.items()},
                    **{f"prov__{q}": per[a] for a, q in taois.items()}, "stratum__urban": per["TH_2026_X"]}
            rows += [{"seed": sd, "method": m, "key": k, "cm": json.dumps(c.tolist())} for k, c in keys.items()]
        pd.DataFrame(rows).to_csv(out / f"baselines_v2_test{'' if sd == 42 else '_s1337'}.csv", index=False)
    rows = []
    for m in ("rf_B_t", "rf_D_t"):
        for k in ["all"] + [f"aoi__{a}" for a in cv_aois]:
            rows.append({"seed": 42, "method": m, "key": k, "flood_f2": rng.uniform(.6, .9), "flood_iou": .5,
                         "flood_precision": .6, "flood_recall": .8})
    pd.DataFrame(rows).to_csv(out / "baselines_v2_cv.csv", index=False)
    pd.DataFrame({"n_seeds": [5], "seeds": ["42"], "flood_f2_mean": [.8], "flood_f2_std": [.001]},
                 index=pd.Index(["rf_D_t"], name="method")).to_csv(out / "baselines_v2_test_seeds.csv")
    np.savez(out / "baselines_v2_test_rf_hists.npz", **{"rf_D::all": _h(rng)})
    (out / "baselines_v2_rf_thresholds.json").write_text(json.dumps({"rf_D": 0.57}))

    m = _load("16_report_figures")
    assert m.main(["--boot", "50"], drive=drive, outputs=out) == 0
    rep = out / "report"
    for f in ("fig_loss_curves_unet.png", "fig_loss_curves_dlv3p.png", "fig_confusion.png", "fig_roc_pr.png",
              "fig_threshold_sensitivity.png", "fig_reliability.png", "fig_per_aoi_test.png", "tab_main_results.csv",
              "tab_model_input_cv.csv", "tab_variance_cv.csv", "tab_per_aoi_test.csv", "tab_bootstrap_test.csv",
              "tab_subgroups_test.csv"):
        assert (rep / f).exists(), f
    v = pd.read_csv(rep / "tab_variance_cv.csv").set_index("source")
    parts = v.loc[["AOI", "model", "input", "model x input", "residual (AOI x model/input)"], "sum_sq"].sum()
    assert abs(parts - v.loc["total", "sum_sq"]) < 1e-9
    b = pd.read_csv(rep / "tab_bootstrap_test.csv")
    r = b[b.model == "U-Net D"].iloc[0]
    assert r.pooled_ci_lo <= r.pooled_f2 <= r.pooled_ci_hi
    assert set(pd.read_csv(rep / "tab_model_input_cv.csv").model) == {"U-Net", "DeepLabV3+", "RF"}
    pa = pd.read_csv(rep / "tab_per_aoi_test.csv")
    assert len(pa) == 3 and set(pa.provider) == {"gistda", "philsa", "unosat"}
