"""Step 2: do uninformative features hurt the MLP more than boosting?

Adapts Section 5.3 of Grinsztajn, Oyallon and Varoquaux (2022),
https://arxiv.org/abs/2207.08815.

Plan, written before the first run of this script:
- Arms: original 13 features; + 13, 26 or 52 independent standard Gaussian
  columns; the 7 features left after dropping the 6 least important ones
  (random-forest importance computed on the training window only).
- Primary comparison: + 13 columns, as many as the original features.
- Hypothesis: MAE rises by a larger percentage for the MLP than for boosting.
  We call it supported if the mean difference is positive and it is positive
  in at least 4 of the 5 windows.
- Robustness check: repeat with a random 25% of the training days. The paper's
  argument predicts a larger penalty for the MLP when data are scarce.
- Both models keep the settings chosen in step 1. Seeds change the noise, the
  sampled days and the MLP initialisation. All arms use the same seed numbers,
  but the initial weights still differ because the input size differs.
"""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

import models as m
from data import FEATURES, ROOT, development, load, sample_days, windows

OUT = ROOT / "results"
SEEDS = range(5)
NOISE_COUNTS = [13, 26, 52]
KEEP = 7


def important_features(train):
    forest = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                              max_features=0.5, random_state=0))
    forest.fit(train[FEATURES], train["cnt"])
    order = np.argsort(forest[-1].feature_importances_)[::-1]
    return [FEATURES[i] for i in order[:KEEP]]


def run(window, train, valid, fraction, seed, settings):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if fraction < 1:
        train = sample_days(train, fraction, seed)
    rng = np.random.default_rng(1000 + seed)
    noise = [f"noise_{i}" for i in range(max(NOISE_COUNTS))]

    def with_noise(df):
        values = rng.standard_normal((len(df), len(noise)))
        return df.join(pd.DataFrame(values, columns=noise, index=df.index))

    train, valid = with_noise(train), with_noise(valid)
    kept = important_features(train)
    arms = {"original": FEATURES, "top 7": kept}
    arms |= {f"+{k} noise": FEATURES + noise[:k] for k in NOISE_COUNTS}

    rows = []
    for family in ("Boosting", "MLP"):
        for arm, features in arms.items():
            model = m.BUILDERS[family](features=features, seed=seed,
                                       **settings[family]["args"])
            pred = m.fit_predict(model, train, valid, features)
            rows.append({"family": family, "arm": arm, "train_share": fraction,
                         "window": window, "seed": seed, "n_train": len(train),
                         **m.scores(valid["cnt"], pred),
                         "features": " ".join(kept) if arm == "top 7" else ""})
    return rows


def summarise(runs):
    """Percentage change in MAE against the original features, per window."""
    mae = runs.groupby(["train_share", "family", "arm", "window"], sort=False)["MAE"].mean()
    change = mae.unstack("arm")
    original = change.pop("original")
    change = (change.div(original, axis=0) - 1) * 100
    change = change.stack().unstack("window")[runs["window"].unique()]
    change.insert(0, "mean", change.mean(axis=1))
    return mae, change


def main():
    settings = json.loads((OUT / "selected.json").read_text())["best_by_family"]
    folds = list(windows(development(load())))
    jobs = [delayed(run)(name, tr, va, fraction, seed, settings)
            for name, tr, va in folds for fraction in (1.0, 0.25) for seed in SEEDS]
    runs = pd.DataFrame([row for rows in Parallel(n_jobs=-1)(jobs) for row in rows])
    runs.to_csv(OUT / "paper_runs.csv", index=False, float_format="%.4f")

    mae, change = summarise(runs)
    means = mae.groupby(["train_share", "family", "arm"], sort=False).mean().unstack("arm")
    means.to_csv(OUT / "paper_mae.csv", float_format="%.3f")
    change.to_csv(OUT / "paper_change_percent.csv", float_format="%.3f")
    print("Mean MAE\n", means.round(2).to_string())
    print("\nChange in MAE, %\n", change.round(1).to_string())

    gap = change.xs("MLP", level="family") - change.xs("Boosting", level="family")
    gap.to_csv(OUT / "paper_gap_points.csv", float_format="%.3f")
    print("\nMLP change minus boosting change, percentage points\n",
          gap.round(1).to_string())


if __name__ == "__main__":
    main()
