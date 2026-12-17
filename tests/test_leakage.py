"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import (FEATURES, HISTORY, LEAKY, TEST_START, add_history,  # noqa: E402
                  development, load, load_raw, windows)


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.df = load_raw(), load()

    def test_target_parts_are_not_available(self):
        self.assertFalse(set(LEAKY) & set(self.df.columns))
        self.assertFalse({"cnt", *LEAKY} & set(FEATURES))

    def test_history_ignores_the_forecast_day_and_later(self):
        for day in ("2011-07-04", "2012-03-10", "2012-10-30"):
            day = pd.Timestamp(day)
            changed = self.raw.copy()
            changed.loc[changed["date"] >= day, "cnt"] = 10**6
            before, after = add_history(self.raw), add_history(changed)
            upto = before["date"] <= day
            pd.testing.assert_frame_equal(before.loc[upto, HISTORY],
                                          after.loc[upto, HISTORY])

    def test_history_values_by_hand(self):
        counts = self.raw.set_index(["date", "hr"])["cnt"]
        row = self.df.set_index(["date", "hr"]).loc[(pd.Timestamp("2012-05-14"), 8)]
        self.assertEqual(row["lag_1d"], counts[(pd.Timestamp("2012-05-13"), 8)])
        self.assertEqual(row["lag_7d"], counts[(pd.Timestamp("2012-05-07"), 8)])
        # 14 May is a Monday: the latest earlier working day is Friday 11 May.
        self.assertEqual(row["last_same_type"],
                         counts[(pd.Timestamp("2012-05-11"), 8)])

    def test_windows_move_forward_and_exclude_test(self):
        seen = None
        for _, train, valid in windows(development(self.df)):
            self.assertLess(train["date"].max(), valid["date"].min())
            self.assertLess(valid["date"].max(), TEST_START)
            if seen is not None:
                self.assertLess(seen, valid["date"].min())
            seen = valid["date"].max()


if __name__ == "__main__":
    unittest.main()
