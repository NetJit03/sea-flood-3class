"""Phase 9f: hyperparameter tuning of the selected set with a held-out decision (DESIGN row 50).

  python scripts/15_tune.py tune                 # random search on the TUNE folds until the time budget
  python scripts/15_tune.py status               # trials so far
  python scripts/15_tune.py cv                   # best trial -> full 10-fold CV (protocol of rows 42-44)
  python scripts/15_tune.py decide               # tuned vs default on the DECIDE folds -> decision.json

Then `12_cv_v2.py final --set D --seed 42/1337/2026/2718/3141` reads decision.json and trains the winner.

Search: Optuna RandomSampler (seed 42, +number of earlier trials when a session resumes) over lr (1e-4..1e-3, log), lovasz_weight (0.25..2, log),
curriculum_hard_share (0.1..0.5); trial 0 = current defaults. Each trial trains the TUNE folds in a
fixed order (hardest first); after each fold the pooled out-of-fold flood F2 (best threshold) is
reported and the trial is pruned by the median stopping rule (Optuna MedianPruner, after 4 trials).
Every fold is always trained in full, so pruning does not favour fast learners. Budget: at least
--min-trials, then new trials start until --until (Asia/Bangkok); a trial running at the deadline
finishes. Runs are stored per parameter set (hash) on Drive, so an interrupted trial resumes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.cv import N_BINS, cm_at_threshold, flood_scores, pick_threshold, threshold_table  # noqa: E402
from src.utils import load_config  # noqa: E402

TUNE_FOLDS = [6, 5, 2, 4, 3]       # Sumatra, Johor, Ubon/NE, Khammouan, Upper Central (row 50)
DECIDE_FOLDS = [0, 1, 7, 8, 9]     # South TH, Laos 2024, Central, Salavan, Luang Namtha
DEFAULTS = {"lr": 3e-4, "lovasz_weight": 1.0, "curriculum_hard_share": 0.2}
TZ = ZoneInfo("Asia/Bangkok")
MARGIN = 0.01


def _cv():
    spec = importlib.util.spec_from_file_location("cv12", ROOT / "scripts" / "12_cv_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def phash(p: dict) -> str:
    s = json.dumps({k: round(float(p[k]), 8) for k in sorted(p)}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def apply_params(cfg: dict, p: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["train"]["lr"] = float(p["lr"])
    c["train_v2"]["lovasz_weight"] = float(p["lovasz_weight"])
    c["train_v2"]["curriculum_hard_share"] = float(p["curriculum_hard_share"])
    return c


def load_hist(rdir: Path):
    z = np.load(rdir / "oof_hist.npz")
    return z["all"], {k[5:]: z[k] for k in z.files if k.startswith("aoi__")}


def pooled_scores(dirs: list[Path], beta: float, t: float | None = None) -> dict:
    """Pooled flood F-beta over the given fold runs (best threshold unless t given) + per-AOI mean."""
    h, per = np.zeros((3, N_BINS, 2), np.int64), {}
    for d in dirs:
        a, pa = load_hist(d)
        h += a
        for k, v in pa.items():
            per[k] = per.get(k, 0) + v
    t = pick_threshold(h, beta) if t is None else t
    fb = f"f{beta:g}"
    s = flood_scores(cm_at_threshold(h, t), beta)
    macro = float(np.mean([flood_scores(cm_at_threshold(v, t), beta)[fb] for v in per.values()])) if per else float("nan")
    return {"threshold": t, "pooled_" + fb: s[fb], "macro_" + fb: macro, "iou": s["iou"],
            "recall": s["recall"], "precision": s["precision"]}


class Ctx:
    def __init__(self, args, drive, outputs):
        self.cv = _cv()
        self.cfg = load_config()
        self.args = args
        self.drive = drive or Path(self.cfg["project"]["drive_root"])
        self.outputs = outputs or ROOT / self.cfg["paths"]["outputs"]
        self.runs = self.drive / "outputs" / "runs_v2"
        self.ckpt = self.drive / "checkpoints_v2"
        self.tdir = self.outputs / "tune_v2"
        self.tdir.mkdir(parents=True, exist_ok=True)
        self.beta = self.cfg["train_v2"]["f_beta"]
        self._store = None

    def store(self):
        if self._store is None:
            folds = pd.read_csv(self.outputs / "cv_v2_folds.csv", dtype={"aoi_id": str, "cv_group": str})
            excl = self.cv.read_excluded([self.outputs / "visual_check_exclude.csv",
                                          self.outputs / "visual_check_v2pool_exclude.csv"])
            self._store = self.cv.pool_store(self.drive, folds, excl)
            fold_of = folds.set_index("aoi_id").fold.to_dict()
            self.pf = np.array([fold_of[a] for a in self._store.aoi])
            print(f"pool: {len(self._store)} patches, {len(set(self._store.windows))} windows, {len(excl)} excluded")
        return self._store

    def train_fold(self, params: dict, k: int, prefix: str, epochs: int, early: bool) -> Path:
        st = self.store()
        name = f"{prefix}_{self.args.set}_{phash(params)}_f{k}"
        rdir, cdir = self.runs / "tune" / name, self.ckpt / "tune" / name
        rdir.mkdir(parents=True, exist_ok=True)
        src = self.runs / f"cv_{self.args.set}_s42_f{k}"          # same train patches, same seed:
        for f in ("norm_stats.json", "difficulty.csv"):          # reuse instead of recomputing
            if (src / f).exists() and not (rdir / f).exists():
                shutil.copy(src / f, rdir / f)
        self.cv.run_training(apply_params(self.cfg, params), st, np.flatnonzero(self.pf != k), np.flatnonzero(self.pf == k),
                             self.args.set, 42, rdir, cdir, epochs, early, not self.args.no_pretrained, self.args.max_steps)
        (rdir / "params.json").write_text(json.dumps(params))
        return rdir


def cmd_tune(c: Ctx) -> int:
    import optuna
    a = c.args
    local = Path("/tmp") / "tune_v2_study.db"
    persist = c.tdir / "study.db"
    if persist.exists():
        shutil.copy(persist, local)
    elif local.exists():
        local.unlink()
    study = optuna.create_study(study_name="tune_v2", storage=f"sqlite:///{local}", load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.RandomSampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=0))
    # A fresh RandomSampler(seed=42) replays the same sequence in every new session, so a resumed study
    # would repeat the parameters already tried. Seed each session by the trials already in the study.
    study.sampler = optuna.samplers.RandomSampler(seed=42 + len(study.trials))
    print(f"study: {len(study.trials)} trials so far; sampler seed {42 + len(study.trials)}")
    S = optuna.trial.TrialState
    for t in study.get_trials(deepcopy=False, states=(S.RUNNING,)):     # died with the last session
        study.tell(t.number, state=S.FAIL)
        study.enqueue_trial(t.params)                                   # retried; its finished folds are reused
        print(f"trial {t.number} was interrupted: re-queued {t.params}")
    if not study.trials:
        study.enqueue_trial(DEFAULTS)
    folds = [int(x) for x in a.tune_folds.split(",")]

    def objective(trial):
        p = {"lr": trial.suggest_float("lr", 1e-4, 1e-3, log=True),
             "lovasz_weight": trial.suggest_float("lovasz_weight", 0.25, 2.0, log=True),
             "curriculum_hard_share": trial.suggest_float("curriculum_hard_share", 0.1, 0.5)}
        dirs = []
        for i, k in enumerate(folds):
            dirs.append(c.train_fold(p, k, "tune", a.max_epochs, True))
            sc = pooled_scores(dirs, c.beta)
            trial.set_user_attr("latest", sc)
            trial.set_user_attr("folds_done", i + 1)
            trial.report(sc["pooled_f%g" % c.beta], step=i)
            shutil.copy(local, persist)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("hash", phash(p))
        return sc["pooled_f%g" % c.beta]

    deadline = datetime.strptime(a.until, "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    while True:
        done = len(study.get_trials(deepcopy=False, states=(S.COMPLETE, S.PRUNED)))
        if done >= a.min_trials and datetime.now(TZ) >= deadline:
            break
        if a.max_trials and done >= a.max_trials:
            break
        study.optimize(objective, n_trials=1, catch=())
        shutil.copy(local, persist)
        print_status(study)
    print(f"budget reached: {done} trials (deadline {a.until}, min {a.min_trials})")
    return 0


def print_status(study) -> pd.DataFrame:
    rows = []
    for t in study.trials:
        sc = t.user_attrs.get("latest", {})
        rows.append({"trial": t.number, "state": t.state.name, **t.params,
                     "folds_done": t.user_attrs.get("folds_done", 0), "pooled_f2": sc.get("pooled_f2", np.nan),
                     "macro_f2": sc.get("macro_f2", np.nan), "threshold": sc.get("threshold", np.nan)})
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    return df


def load_study(c: Ctx):
    import optuna
    persist = c.tdir / "study.db"
    if not persist.exists():
        raise SystemExit("no study yet: run `15_tune.py tune` first")
    local = Path("/tmp") / "tune_v2_study_ro.db"
    shutil.copy(persist, local)
    return optuna.load_study(study_name="tune_v2", storage=f"sqlite:///{local}")


def best_params(c: Ctx) -> dict:
    import optuna
    st = load_study(c)
    comp = st.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    if not comp:
        raise SystemExit("no complete trial yet")
    b = max(comp, key=lambda t: t.value)
    return {"trial": b.number, "value_tune_folds": b.value, **b.params}


def cmd_cv(c: Ctx) -> int:
    bp_path = c.tdir / "best_params.json"
    if bp_path.exists():
        bp = json.loads(bp_path.read_text())
        print(f"best params already fixed: {bp}")
    else:
        bp = best_params(c)
        bp["fixed_at"] = time.strftime("%Y-%m-%d %H:%M")
        bp_path.write_text(json.dumps(bp, indent=2))
    p = {k: bp[k] for k in DEFAULTS}
    c.store()
    for k in sorted(set(c.pf)):
        c.train_fold(p, int(k), "cvt", c.args.epochs or c.cfg["train_v2"]["epochs"], True)
    print("tuned 10-fold CV finished:", p)
    return 0


def cmd_decide(c: Ctx) -> int:
    bp = json.loads((c.tdir / "best_params.json").read_text())
    p = {k: bp[k] for k in DEFAULTS}
    s, fb = c.args.set, f"f{c.beta:g}"
    dec = [int(x) for x in c.args.decide_folds.split(",")]
    folds = sorted({int(x) for x in pd.read_csv(c.outputs / "cv_v2_folds.csv").fold})
    d_dirs = lambda ks: [c.runs / f"cv_{s}_s42_f{k}" for k in ks]                            # noqa: E731
    t_dirs = lambda ks: [c.runs / "tune" / f"cvt_{s}_{phash(p)}_f{k}" for k in ks]            # noqa: E731
    for d in d_dirs(folds) + t_dirs(folds):
        if not (d / "result.json").exists():
            raise SystemExit(f"missing finished run {d}")
    same_params = phash(p) == phash(DEFAULTS)
    rows = {}
    for name, f in (("default", d_dirs), ("tuned", t_dirs)):
        rows[name] = {"decide_folds": pooled_scores(f(dec), c.beta), "all_folds": pooled_scores(f(folds), c.beta)}
        res = [json.loads((d / "result.json").read_text())["best_epoch"] for d in f(folds)]
        rows[name]["epochs_final"] = int(np.median(res)) + 1
    gain = rows["tuned"]["decide_folds"]["pooled_" + fb] - rows["default"]["decide_folds"]["pooled_" + fb]
    macro_ok = rows["tuned"]["decide_folds"]["macro_" + fb] >= rows["default"]["decide_folds"]["macro_" + fb]
    win = "tuned" if (gain >= MARGIN and macro_ok and not same_params) else "default"
    out = {"set": s, "winner": win, "rule": f"tuned if pooled {fb} on decide folds {dec} >= default + {MARGIN} and macro {fb} not lower",
           "gain_pooled": gain, "macro_not_lower": bool(macro_ok), "params_tuned": p, "params_default": DEFAULTS,
           "params_winner": p if win == "tuned" else DEFAULTS,
           "threshold_winner": rows[win]["all_folds"]["threshold"], "epochs_winner": rows[win]["epochs_final"],
           "runs_winner": [str(d) for d in (t_dirs(folds) if win == "tuned" else d_dirs(folds))],
           "scores": rows, "decided_at": time.strftime("%Y-%m-%d %H:%M")}
    path = c.tdir / "decision.json"
    if path.exists() and json.loads(path.read_text())["winner"] != win:
        raise SystemExit(f"{path} already holds a different decision; refusing to overwrite")
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("winner", "gain_pooled", "macro_not_lower", "params_winner",
                                         "threshold_winner", "epochs_winner")}, indent=1))
    print(pd.DataFrame({n: {**{f"decide_{k}": v for k, v in r["decide_folds"].items()},
                            **{f"all_{k}": v for k, v in r["all_folds"].items()}} for n, r in rows.items()}).round(4))
    return 0


def main(argv=None, drive: Path | None = None, outputs: Path | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "status", "cv", "decide"])
    ap.add_argument("--set", default="D", choices=list("ABCDE"))
    ap.add_argument("--tune-folds", default=",".join(map(str, TUNE_FOLDS)))
    ap.add_argument("--decide-folds", default=",".join(map(str, DECIDE_FOLDS)))
    ap.add_argument("--min-trials", type=int, default=12)
    ap.add_argument("--max-trials", type=int, default=0, help="testing only")
    ap.add_argument("--until", default="2026-12-18 08:00", help="Asia/Bangkok; no new trial starts after this")
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=None, help="cv: max epochs (default config, 40)")
    ap.add_argument("--max-steps", type=int, default=None, help="testing only")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)
    c = Ctx(args, drive, outputs)
    if args.cmd == "status":
        print_status(load_study(c)); return 0
    return {"tune": cmd_tune, "cv": cmd_cv, "decide": cmd_decide}[args.cmd](c)


if __name__ == "__main__":
    raise SystemExit(main())
