"""Download the hourly bike-sharing data and build day-ahead features.

Forecast setting: at midnight, before day D starts, predict rentals for every
hour of D. Anything that depends on rental counts may use days up to D-1 only.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "hour.csv"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"

CATEGORICAL = ["hr", "weekday", "weathersit"]
CALENDAR_WEATHER = ["hr", "weekday", "workingday", "holiday", "weathersit",
                    "temp", "atemp", "hum", "windspeed"]
HISTORY = ["lag_1d", "lag_7d", "last_same_type", "level_7d"]
FEATURES = CALENDAR_WEATHER + HISTORY
# casual + registered == cnt, so both are the answer itself and are never loaded.
LEAKY = ["casual", "registered"]

WARMUP_DAYS = 14
TEST_START = pd.Timestamp("2012-10-01")
WINDOW_STARTS = pd.to_datetime(
    ["2011-12-01", "2012-02-01", "2012-04-01", "2012-06-01", "2012-08-01"])


def download():
    if not CSV.exists():
        CSV.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        CSV.write_bytes(archive.read("hour.csv"))
    digest = hashlib.sha256(CSV.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{CSV} has an unexpected checksum: {digest}")


def load_raw():
    download()
    df = pd.read_csv(CSV, parse_dates=["dteday"]).drop(columns=LEAKY)
    return df.rename(columns={"dteday": "date"})


def add_history(df):
    """Add features built from rentals on days strictly before each row's day."""
    df = df.copy()
    days = pd.date_range(df["date"].min(), df["date"].max())
    # One row per day, one column per hour; hours absent from the file stay NaN.
    grid = df.pivot(index="date", columns="hr", values="cnt").reindex(days)
    working = df.groupby("date")["workingday"].first().reindex(days)

    same_type = pd.DataFrame(index=days, columns=grid.columns, dtype=float)
    for kind in (0, 1):
        is_kind = (working == kind).to_numpy()
        # Latest earlier day of this type with a recorded count for that hour.
        previous = grid.mul(np.where(is_kind, 1.0, np.nan), axis=0).ffill().shift(1)
        same_type[is_kind] = previous[is_kind]

    tables = {
        "lag_1d": grid.shift(1),
        "lag_7d": grid.shift(7),
        "last_same_type": same_type,
    }
    for name, table in tables.items():
        long = table.stack().rename(name)
        long.index.names = ["date", "hr"]
        df = df.join(long, on=["date", "hr"])
    level = grid.mean(axis=1).shift(1).rolling(7, min_periods=3).mean()
    df["level_7d"] = df["date"].map(level)
    return df


def load():
    df = add_history(load_raw())
    first = df["date"].min() + pd.Timedelta(days=WARMUP_DAYS)
    return df[df["date"] >= first].reset_index(drop=True)


def development(df):
    return df[df["date"] < TEST_START]


def windows(df):
    """Yield (name, train, validation): expanding train, next two months."""
    ends = list(WINDOW_STARTS[1:]) + [TEST_START]
    for start, end in zip(WINDOW_STARTS, ends):
        train = df[df["date"] < start]
        valid = df[(df["date"] >= start) & (df["date"] < end)]
        last = end - pd.Timedelta(days=1)
        yield f"{start:%b %Y}-{last:%b %Y}", train, valid


def sample_days(train, fraction, seed):
    """Keep a random share of whole days, so only the amount of data changes."""
    days = np.sort(train["date"].unique())
    rng = np.random.default_rng(seed)
    keep = rng.choice(days, size=round(len(days) * fraction), replace=False)
    return train[train["date"].isin(keep)]
