"""Step 1: compare baselines, model families and settings on five time windows.

Never reads rows from the test period. Writes results/validation*.csv and
results/selected.json.
"""
import json
import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

import models as m
from data import CALENDAR_WEATHER, FEATURES, ROOT, development, load, windows

OUT = ROOT / "results"
SEEDS = range(3)

# (family, setting label, builder arguments). "raw target", "no history" and the
# leaf counts each change one choice of the Boosting reference, which is
# log target, 31 leaves, with history. One extra row combines two of them.
CANDIDATES = [
    ("Ridge", "alpha=1", {"alpha": 1.0}),
    ("Ridge", "alpha=10", {"alpha": 10.0}),
    ("Ridge", "alpha=100", {"alpha": 100.0}),
    ("Boosting", "reference", {}),
    ("Boosting", "raw target", {"log_target": False}),
    ("Boosting", "no history", {"features": CALENDAR_WEATHER}),
    ("Boosting", "15 leaves", {"max_leaf_nodes": 15}),
    ("Boosting", "63 leaves", {"max_leaf_nodes": 63}),
    ("Boosting", "raw target, 63 leaves",
     {"log_target": False, "max_leaf_nodes": 63}),
    ("MLP", "alpha=0.0001", {"alpha": 0.0001}),
    ("MLP", "alpha=0.01", {"alpha": 0.01}),
    ("MLP", "alpha=0.1", {"alpha": 0.1}),
    ("MLP", "alpha=1", {"alpha": 1.0}),
    ("MLP", "alpha=0.01, raw target", {"alpha": 0.01, "log_target": False}),
]


def run(window, train, valid, family, setting, args, seed):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if family == "Baseline":
        model = {"hourly mean": m.HourlyMean, "last week": m.LastWeek}[setting]()
        features = FEATURES
    else:
        model = m.BUILDERS[family](seed=seed, **args)
        features = args.get("features", FEATURES)
    pred = m.fit_predict(model, train, valid, features)
    row = {"family": family, "setting": setting, "window": window, "seed": seed,
           "n_train": len(train), "n_valid": len(valid),
           **m.scores(valid["cnt"], pred)}
    return row


def main():
    OUT.mkdir(exist_ok=True)
    folds = list(windows(development(load())))
    specs = [("Baseline", s, {}) for s in ("hourly mean", "last week")] + CANDIDATES
    jobs = [delayed(run)(name, tr, va, family, setting, args, seed)
            for name, tr, va in folds
            for family, setting, args in specs
            for seed in (SEEDS if family == "MLP" else [0])]
    runs = pd.DataFrame(Parallel(n_jobs=-1)(jobs))
    runs.to_csv(OUT / "validation_runs.csv", index=False, float_format="%.4f")
    # Average seeds first, so each window has one score per candidate.
    by_window = (runs.groupby(["family", "setting", "window"], sort=False)
                 [["MAE", "RMSE", "R2"]].mean().reset_index())
    table = by_window.pivot(index=["family", "setting"], columns="window",
                            values="MAE")[[f[0] for f in folds]]
    table.insert(0, "mean MAE", table.mean(axis=1))
    table.insert(1, "SD across windows", table.iloc[:, 1:].std(axis=1))
    for metric in ("RMSE", "R2"):
        table[f"mean {metric}"] = by_window.groupby(["family", "setting"])[metric].mean()
    table = table.sort_values("mean MAE")
    table.to_csv(OUT / "validation.csv", float_format="%.3f")
    print(table.round(2).to_string())

    best = {}
    for family in m.BUILDERS:
        setting = table.loc[family]["mean MAE"].idxmin()
        args = next(a for f, s, a in CANDIDATES if (f, s) == (family, setting))
        best[family] = {"setting": setting, "args": args,
                        "mean_MAE": round(float(table.loc[(family, setting), "mean MAE"]), 3)}
    winner = min(best, key=lambda f: best[f]["mean_MAE"])
    (OUT / "selected.json").write_text(
        json.dumps({"winner": winner, "best_by_family": best}, indent=2) + "\n")
    print("Selected:", winner, best[winner])


if __name__ == "__main__":
    main()
