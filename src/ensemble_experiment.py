"""Step 4: does averaging models that disagree improve the forecast?

Uses the ambiguity decomposition of Krogh and Vedelsby (1994), "Neural Network
Ensembles, Cross Validation, and Active Learning", NIPS 7, pages 231-238:
for squared error and positive weights that sum to one,
    ensemble error = weighted mean error of the members - ambiguity,
where ambiguity is the weighted variance of the members around their average.

Plan, written before the first run of this script:
- Arms: one MLP; the average of 5 MLPs that differ only in the seed; half
  boosting and half that MLP average (the paper suggests mixing model types).
- Hypothesis 1: averaging 5 MLPs lowers mean validation MAE by at least 2 bikes.
- Hypothesis 2: the mix has a lower MAE than the 5-MLP average in at least
  4 of 5 windows.
- Change in conditions: 25% of the training days. Networks should disagree
  more, so we expect averaging to help more.
- Every arm is repeated with three separate groups of 5 seeds and averaged.
- Rule: the arm with the lowest mean validation MAE on all training days is
  then scored on the test period. This is a second use of that period: the
  single MLP was scored on it earlier (src/final_test.py).
"""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

import models as m
from data import (FEATURES, ROOT, TEST_START, development, load, sample_days,
                  windows)
from final_test import block_interval

OUT = ROOT / "results"
GROUPS = 3
SIZE = 5
ARMS = ["one MLP", "5 MLPs", "5 MLPs + boosting"]


def fit(family, args, train, valid, seed):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    return m.fit_predict(m.BUILDERS[family](seed=seed, **args), train, valid)


def decompose(y, members, weights):
    """Return ensemble MSE, weighted mean member MSE and ambiguity."""
    average = weights @ members
    error = np.mean((y - average) ** 2)
    member_error = weights @ np.mean((y - members) ** 2, axis=1)
    ambiguity = np.mean(weights @ (members - average) ** 2)
    assert np.isclose(error, member_error - ambiguity)
    return error, member_error, ambiguity


def arm_scores(y, networks, boosting):
    """Score the three arms for one group of 5 networks."""
    one = pd.DataFrame([m.scores(y, p) for p in networks]).mean().to_dict()
    rows = [{"arm": ARMS[0], **one}]
    for arm, members, weights in (
            (ARMS[1], networks, np.full(SIZE, 1 / SIZE)),
            (ARMS[2], np.vstack([networks, boosting]),
             np.array([0.5 / SIZE] * SIZE + [0.5]))):
        error, member_error, ambiguity = decompose(y, members, weights)
        rows.append({"arm": arm, **m.scores(y, weights @ members), "MSE": error,
                     "mean member MSE": member_error, "ambiguity": ambiguity})
    return rows


def predict_all(jobs, settings):
    """Fit 15 networks and, per distinct training set, boosting."""
    return Parallel(n_jobs=-1)(
        delayed(fit)(family, settings[family]["args"], train, valid, seed)
        for train, valid, family, seed in jobs)


def main():
    settings = json.loads((OUT / "selected.json").read_text())["best_by_family"]
    df = load()
    keys, jobs = [], []
    for name, train, valid in windows(development(df)):
        for share in (1.0, 0.25):
            for group in range(GROUPS):
                part = train if share == 1 else sample_days(train, share, group)
                for i in range(SIZE):
                    keys.append((share, name, group, "MLP"))
                    jobs.append((part, valid, "MLP", group * SIZE + i))
                keys.append((share, name, group, "Boosting"))
                jobs.append((part, valid, "Boosting", 0))
    preds = predict_all(jobs, settings)

    rows = []
    for key in dict.fromkeys(k[:3] for k in keys):
        pick = [i for i, k in enumerate(keys) if k[:3] == key]
        networks = np.array([preds[i] for i in pick if keys[i][3] == "MLP"])
        boosting = next(preds[i] for i in pick if keys[i][3] == "Boosting")
        y = jobs[pick[0]][1]["cnt"].to_numpy()
        for row in arm_scores(y, networks, boosting):
            rows.append({"train_share": key[0], "window": key[1], "group": key[2], **row})
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "ensemble_runs.csv", index=False, float_format="%.4f")

    mae = (runs.groupby(["train_share", "arm", "window"], sort=False)["MAE"].mean()
           .unstack("window"))
    mae.insert(0, "mean", mae.mean(axis=1))
    mae.to_csv(OUT / "ensemble_mae.csv", float_format="%.3f")
    print("Validation MAE\n", mae.round(1).to_string())
    parts = (runs[runs["arm"] != ARMS[0]]
             .groupby(["train_share", "arm"], sort=False)
             [["mean member MSE", "ambiguity", "MSE"]].mean())
    parts.round(1).to_csv(OUT / "ensemble_decomposition.csv")
    print("\nDecomposition of squared error\n", parts.round(0).to_string())
    print("\nSpread of MAE between groups of seeds (SD, mean over windows)\n",
          runs.groupby(["train_share", "arm", "window"])["MAE"].std()
          .groupby(["train_share", "arm"]).mean().round(2).to_string())

    best = mae.loc[1.0]["mean"].idxmin()
    print("\nSelected on validation:", best)

    train, test = development(df), df[df["date"] >= TEST_START].copy()
    jobs = [(train, test, "MLP", s) for s in range(GROUPS * SIZE)]
    jobs.append((train, test, "Boosting", 0))
    preds = np.array(predict_all(jobs, settings))
    y = test["cnt"].to_numpy()
    scored = pd.DataFrame([
        {"group": g, **row} for g in range(GROUPS)
        for row in arm_scores(y, preds[g * SIZE:(g + 1) * SIZE], preds[-1])])
    # All arms are shown for comparison; the choice was made on validation above.
    table = scored.groupby("arm", sort=False)[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    table.columns = [f"{a} {b}" for a, b in table.columns]
    table.to_csv(OUT / "ensemble_test.csv", float_format="%.3f")
    print("\nTest\n", table.round(3).to_string())

    # Error of the chosen arm and of one MLP for every hour, averaged over groups.
    single, final = [], []
    for g in range(GROUPS):
        nets = preds[g * SIZE:(g + 1) * SIZE]
        single.append(np.abs(nets - y).mean(axis=0))
        average = nets.mean(axis=0)
        if best == ARMS[2]:
            average = 0.5 * average + 0.5 * preds[-1]
        final.append(np.abs((nets if best == ARMS[0] else average) - y))
    test["abs_error"] = np.mean(final, axis=0)
    test["single"] = np.mean(single, axis=0)
    gain = (test["single"] - test["abs_error"]).mean()
    low, high = block_interval(test, "single")
    print(f"MAE reduction vs one MLP: {gain:.2f} [{low:.2f}, {high:.2f}]")
    (OUT / "ensemble_selected.json").write_text(json.dumps(
        {"selected_on_validation": best, "test_mae_reduction_vs_one_mlp": round(gain, 2),
         "ci95_7day_blocks": [round(low, 2), round(high, 2)]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
