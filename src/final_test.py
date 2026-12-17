"""Step 3: evaluate the model chosen in step 1 on October-December 2012.

Run after all modelling choices are fixed. Only the selected model and the two
baselines are scored here.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import models as m
from data import ROOT, TEST_START, development, load

OUT = ROOT / "results"
SEEDS = range(5)


def add_groups(df):
    df = df.copy()
    df["Day type"] = np.where(df["workingday"] == 1, "working day", "weekend/holiday")
    df["Hour"] = pd.cut(df["hr"], [-1, 5, 9, 15, 19, 23],
                        labels=["00-05", "06-09", "10-15", "16-19", "20-23"]).astype(str)
    df["Weather"] = df["weathersit"].map(
        {1: "clear", 2: "mist/cloud", 3: "light rain/snow", 4: "heavy rain/snow"})
    df["Actual demand"] = pd.cut(df["cnt"], [0, 50, 200, 400, 1000],
                                 labels=["1-50", "51-200", "201-400", "401+"]).astype(str)
    return df


def group_errors(df):
    """Errors by group, using each row's error averaged over seeds."""
    df = add_groups(df)
    parts = []
    for name in ("Day type", "Hour", "Weather", "Actual demand"):
        g = df.groupby(name)
        parts.append(pd.DataFrame({
            "grouping": name, "n": g.size(), "mean rentals": g["cnt"].mean(),
            "MAE": g["abs_error"].mean(), "bias": g["pred"].mean() - g["cnt"].mean(),
            "MAE / mean rentals": g["abs_error"].mean() / g["cnt"].mean(),
        }).rename_axis("group").reset_index())
    return pd.concat(parts)


def block_interval(df, reference, draws=5000):
    """95% bootstrap interval for the MAE reduction, resampling 7-day blocks."""
    day = df.groupby("date").agg(n=("cnt", "size"), model=("abs_error", "sum"),
                                 ref=(reference, "sum"))
    block = (np.arange(len(day)) // 7)
    sums = day.groupby(block).sum().to_numpy()
    rng = np.random.default_rng(0)
    pick = sums[rng.integers(len(sums), size=(draws, len(sums)))].sum(axis=1)
    return np.percentile((pick[:, 2] - pick[:, 1]) / pick[:, 0], [2.5, 97.5])


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    selected = json.loads((OUT / "selected.json").read_text())
    family = selected["winner"]
    args = selected["best_by_family"][family]["args"]
    df = load()
    train, test = development(df), df[df["date"] >= TEST_START].copy()

    rows = []
    for name, model in {"hourly mean": m.HourlyMean(), "last week": m.LastWeek()}.items():
        pred = m.fit_predict(model, train, test)
        test[f"error {name}"] = (test["cnt"] - pred).abs()
        rows.append({"model": name, "seed": 0, **m.scores(test["cnt"], pred)})
    preds = []
    for seed in SEEDS:
        preds.append(m.fit_predict(m.BUILDERS[family](seed=seed, **args), train, test))
        rows.append({"model": family, "seed": seed, **m.scores(test["cnt"], preds[-1])})
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "test_runs.csv", index=False, float_format="%.4f")
    table = runs.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    table.columns = [f"{a} {b}" for a, b in table.columns]
    table.to_csv(OUT / "test.csv", float_format="%.3f")
    print(f"train {len(train)} rows, test {len(test)} rows\n", table.round(3).to_string())

    preds = np.array(preds)
    # Average the error of the five networks, not the error of their average.
    test["abs_error"] = np.abs(preds - test["cnt"].to_numpy()).mean(axis=0)
    test["pred"] = preds.mean(axis=0)
    low, high = block_interval(test, "error last week")
    gain = test["error last week"].mean() - test["abs_error"].mean()
    print(f"MAE reduction vs last week: {gain:.1f} [{low:.1f}, {high:.1f}]")
    (OUT / "test_gain.json").write_text(json.dumps(
        {"mae_reduction_vs_last_week": round(gain, 2),
         "ci95_7day_blocks": [round(low, 2), round(high, 2)]}, indent=2) + "\n")

    groups = group_errors(test)
    groups.to_csv(OUT / "test_groups.csv", index=False, float_format="%.3f")
    print(groups.round(2).to_string(index=False))
    daily = test.groupby("date").agg(hours=("cnt", "size"), actual=("cnt", "mean"),
                                     predicted=("pred", "mean"), MAE=("abs_error", "mean"))
    daily.to_csv(OUT / "test_daily.csv", float_format="%.2f")
    print("Worst days\n", daily.nlargest(8, "MAE").round(1).to_string())


if __name__ == "__main__":
    main()
