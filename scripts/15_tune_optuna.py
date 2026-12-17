"""Phase 9f: hyperparameter tuning of the chosen input set with Optuna (DESIGN row 50).

Pre-registered before any trial ran:
  * search space  lr ~ log-uniform [1e-4, 1e-3]; lovasz_weight ~ U[0.25, 2.0];
                  hard_share (curriculum) ~ U[0.1, 0.5]  (0.5 = no curriculum); gain_common_db ~ U[0.5, 2.0]
  * trial 0       = the untuned configuration (reference on the same folds and budget)
  * sampler       TPE (seed 42), first 10 trials random; pruner: median rule after 2 of the 4 folds
  * tuning folds  the CV folds of TH_2024_SOUTH, LA_2024_BOLIKHAMXAY, TH_2019_UBON, ID_2025_SUMATRA
  * per trial     12 epochs per fold (cosine schedule over 12), same loss/augmentation/curriculum code as the CV
  * objective     pooled out-of-fold flood F2 over the 4 folds, maximised over the threshold
  * budget        20 trials (or --hours), one GPU
  * afterwards    the best configuration gets a full 10-fold CV (12_cv_v2.py train --tag tuned --params ...)
                  and is adopted only if its pooled CV F2 >= untuned CV F2 + 0.01; else the untuned model stays.
The v2 test is never read here.

  python scripts/15_tune_optuna.py --set D                 # resumes the study if it exists
  python scripts/15_tune_optuna.py --set D --report        # table of trials + best params, no training
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.cv import N_BINS, pick_threshold, threshold_table  # noqa: E402
from src.utils import load_config  # noqa: E402

TUNE_GROUPS = ["TH_2024_SOUTH", "LA_2024_BOLIKHAMXAY", "TH_2019_UBON", "ID_2025_SUMATRA"]
SPACE = {"lr": (1e-4, 1e-3, True), "lovasz_weight": (0.25, 2.0, False),
         "hard_share": (0.1, 0.5, False), "gain_common_db": (0.5, 2.0, False)}
EPOCHS, N_TRIALS, MARGIN = 12, 20, 0.01


def _cv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cv12", ROOT / "scripts" / "12_cv_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def pooled_f2(run_dirs: list[Path], beta: float) -> float:
    h = np.zeros((3, N_BINS, 2), np.int64)
    for d in run_dirs:
        h += np.load(d / "oof_hist.npz")["all"]
    t = pick_threshold(h, beta)
    tt = threshold_table(h, beta)
    return float(tt.loc[(tt.threshold - t).abs().idxmin(), f"f{beta:g}"])


def main(argv=None, drive: Path | None = None, outputs: Path | None = None, local_tmp: Path | None = None) -> int:
    import optuna
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list("ABCDE"), default="D")
    ap.add_argument("--trials", type=int, default=N_TRIALS, help="total trials in the study (incl. trial 0)")
    ap.add_argument("--hours", type=float, default=None, help="stop starting new trials after this many hours")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--max-steps", type=int, default=None, help="testing only")
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    cv = _cv()
    cfg0 = load_config()
    drive = drive or Path(cfg0["project"]["drive_root"])
    outputs = outputs or ROOT / cfg0["paths"]["outputs"]
    tune_dir = outputs / "tune_v2"; tune_dir.mkdir(parents=True, exist_ok=True)
    runs_root = drive / "outputs" / "runs_v2" / "tune"
    local_tmp = local_tmp or Path("/tmp/tune_ckpt")
    beta = cfg0["train_v2"]["f_beta"]
    name = f"tune_{args.set}"
    db_drive, db_local = tune_dir / f"{name}.db", local_tmp / f"{name}.db"
    local_tmp.mkdir(parents=True, exist_ok=True)
    if db_drive.exists() and not db_local.exists():
        shutil.copy(db_drive, db_local)                       # resume after a disconnect
    storage = f"sqlite:///{db_local}"
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    for t in study.trials:                                    # trials cut by a disconnect never finish
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
            print(f"trial {t.number} was interrupted -> marked FAIL")

    def save(*_):
        shutil.copy(db_local, db_drive)
        df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
        df.to_csv(tune_dir / f"{name}_trials.csv", index=False)
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if done:
            b = max(done, key=lambda t: t.value)
            ref = next((t.value for t in done if t.number == 0), None)
            (tune_dir / f"{name}_best.json").write_text(json.dumps(
                {"params": b.params, "value": b.value, "trial": b.number, "trial0_untuned_value": ref,
                 "n_complete": len(done), "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                 "space": SPACE, "epochs_per_fold": args.epochs, "folds": TUNE_GROUPS, "saved_at": time.strftime("%Y-%m-%d %H:%M")},
                indent=2))

    if args.report:
        save()
        print(pd.read_csv(tune_dir / f"{name}_trials.csv").round(4).to_string(index=False))
        p = tune_dir / f"{name}_best.json"
        print(p.read_text() if p.exists() else "no complete trial yet")
        return 0

    folds = pd.read_csv(outputs / "cv_v2_folds.csv", dtype={"aoi_id": str, "cv_group": str})
    gfold = folds.drop_duplicates("cv_group").set_index("cv_group").fold.to_dict()
    tune_folds = [int(gfold[g]) for g in TUNE_GROUPS if g in gfold]
    if len(tune_folds) != len(TUNE_GROUPS):
        print(f"note: tuning groups present: {tune_folds} (fixture or changed folds)")
    excl = cv.read_excluded([outputs / "visual_check_exclude.csv", outputs / "visual_check_v2pool_exclude.csv"])
    store = cv.pool_store(drive, folds, excl)
    fold_of = folds.set_index("aoi_id").fold.to_dict()
    pf = np.array([fold_of[a] for a in store.aoi])
    print(f"pool: {len(store)} patches; tuning folds {tune_folds}; epochs/fold {args.epochs}")

    if not study.trials:                                      # trial 0 = untuned reference
        study.enqueue_trial({k: cv.hp_of(cfg0)[k] for k in SPACE})

    def objective(trial):
        params = {k: trial.suggest_float(k, lo, hi, log=lg) for k, (lo, hi, lg) in SPACE.items()}
        cfg = cv.apply_params(cfg0, params)
        dirs = []
        for step, k in enumerate(tune_folds):
            rn = f"t{trial.number:03d}_f{k}"
            rdir, cdir = runs_root / name / rn, local_tmp / name / rn
            if rdir.exists():
                shutil.rmtree(rdir)                           # leftovers of an interrupted trial
            cv.run_training(cfg, store, np.flatnonzero(pf != k), np.flatnonzero(pf == k), args.set, 42,
                            rdir, cdir, args.epochs, True, not args.no_pretrained, args.max_steps)
            shutil.rmtree(cdir, ignore_errors=True)           # checkpoints are not needed after tuning
            dirs.append(rdir)
            val = pooled_f2(dirs, beta)
            trial.set_user_attr(f"f2_after_{step + 1}_folds", val)
            trial.report(val, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return val

    t_end = time.time() + args.hours * 3600 if args.hours else None
    while True:
        n_counted = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
        if n_counted >= args.trials or (t_end and time.time() > t_end):
            break
        study.optimize(objective, n_trials=1, callbacks=[save], catch=())
    save()
    best = json.loads((tune_dir / f"{name}_best.json").read_text())
    print(f"\nbest trial {best['trial']}: F2 {best['value']:.4f} (untuned trial 0: {best['trial0_untuned_value']}) "
          f"params {best['params']}\nSaved {tune_dir / (name + '_best.json')}")
    print(f"next: python scripts/12_cv_v2.py train --set {args.set} --tag tuned --params {tune_dir / (name + '_best.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
