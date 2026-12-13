"""Phase 8b: visual-check bundle on synthetic windows (no Earth Engine)."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_build_blind_bundle_resume_and_summarize(tmp_path):
    t34 = _load("t34", ROOT / "tests" / "test_phase34.py")
    stacks, out = tmp_path / "stacks", tmp_path / "vc"
    stacks.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "val", "test"]):
        name = f"A{i}_w00"; t34._window(stacks, name, seed=i)
        rows.append({"name": name, "aoi_id": f"A{i}", "storm_group": f"S{i}", "split": split,
                     "label_quality": "analyst_unosat", "kind": "flood"})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    vc = _load("v10", ROOT / "scripts" / "10_visual_check.py")
    kw = dict(stacks=stacks, out_dir=out, manifest=tmp_path / "manifest.csv", events=ROOT / "configs" / "events.csv")

    assert vc.main(["build", "--no-s2", "--limit", "2"], **kw) == 0          # partial run (as after a disconnect)
    assert len(pd.read_csv(out / "window_stats.csv")) == 2
    assert vc.main(["build", "--no-s2"], **kw) == 0                         # resumes, finishes the rest
    st = pd.read_csv(out / "window_stats.csv")
    assert len(st) == 4 and st.invisible_frac_of_flood.max() < 0.05       # synthetic flood is SAR-visible
    key = pd.read_csv(out / "review_key.csv")
    assert list(key.window_id) == ["W001", "W002", "W003", "W004"] and set(key.split) == {"train", "val", "test"}
    page = (out / "review" / "review.html").read_text(encoding="utf-8")
    assert "W001" in page and "A0_w00" not in page and "train" not in page.split("<script>")[1].split("const KEYS")[0]
    assert len(list((out / "review" / "img").glob("W*.jpg"))) == 4 and (out / "review_bundle.zip").exists()

    assert vc.main(["vh"], **kw) == 0
    vs = pd.read_csv(out / "vh_stats.csv")
    assert len(vs) == 4 and (vs.invisible_frac_vv_or_vh <= vs.invisible_frac_vv + 1e-9).all()
    assert len(list((out / "review" / "img").glob("W*_vh.jpg"))) == 4 and (out / "vh_bundle.zip").exists()
    import zipfile
    names = zipfile.ZipFile(out / "review_bundle.zip").namelist()
    assert "img/W001_vh.jpg" in names and "review.html" in names
    assert '"vh": "img/W001_vh.jpg"' in (out / "review" / "review.html").read_text(encoding="utf-8")
    ans = pd.DataFrame({"window_id": key.window_id, "align": "ok", "over": ["none", "major", "none", "minor"],
                        "under": "none", "invis_lc": "na", "s2": "cloud",
                        "verdict": ["good", "major", "good", "minor"], "note": ""})
    ans.to_csv(tmp_path / "answers.csv", index=False)
    assert vc.main(["summarize", str(tmp_path / "answers.csv")], exclude_out=tmp_path / "excl.csv", **kw) == 0
    ex = pd.read_csv(tmp_path / "excl.csv")
    assert list(ex.name) == [key.set_index("window_id").loc["W002", "name"]] if key.set_index("window_id").loc["W002", "split"] != "test" else len(ex) == 0
    s = pd.read_csv(out / "summary_by_split.csv").set_index("split")
    assert s.n_windows.sum() == 4 and round((s["verdict=good"] * s.n_windows).sum()) == 2
    assert (out / "summary_by_window.csv").exists() and (out / "summary_by_aoi.csv").exists()


def test_visual_check_tag_uses_P_ids(tmp_path):
    t34 = _load("t34", ROOT / "tests" / "test_phase34.py")
    stacks, out = tmp_path / "stacks", tmp_path / "vc"
    stacks.mkdir()
    t34._window(stacks, "J_w00", seed=3)
    pd.DataFrame([{"name": "J_w00", "aoi_id": "MY_2019_JOHOR", "storm_group": "S", "split": "pool",
                   "label_quality": "analyst_unosat", "kind": "flood"}]).to_csv(tmp_path / "m.csv", index=False)
    vc = _load("v10b", ROOT / "scripts" / "10_visual_check.py")
    kw = dict(stacks=stacks, out_dir=out, manifest=tmp_path / "m.csv", events=ROOT / "configs" / "events_v2.csv")
    assert vc.main(["build", "--no-s2", "--tag", "_v2pool"], **kw) == 0
    assert list(pd.read_csv(out / "review_key.csv").window_id) == ["P001"]
    pd.DataFrame({"window_id": ["P001"], "align": "ok", "over": "major", "under": "none", "invis_lc": "na",
                  "s2": "cloud", "verdict": "major", "note": ""}).to_csv(tmp_path / "a.csv", index=False)
    assert vc.main(["summarize", str(tmp_path / "a.csv"), "--tag", "_v2pool"], exclude_out=tmp_path / "x.csv", **kw) == 0
    assert list(pd.read_csv(tmp_path / "x.csv").name) == ["J_w00"]
