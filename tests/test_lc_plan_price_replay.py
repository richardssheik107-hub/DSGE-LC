"""Calendar edge cases and independent checks of the monthly-price exercise."""
import unittest

import numpy as np

from scripts.lc_evidence import plan_price_replay as check
from scripts.lc_evidence.record import months, read


def synthetic():
    dates = months("2022-11", "2024-05")
    data = []
    for i, m in enumerate(dates[:-1]):
        data.append(dict(month=m, issue=m+"-09 18:00", release=dates[i+1]+"-09 06:00",
                         new_month=check.sc.lag_month(m), actual=i % 6, low=-3., high=-3.,
                         point=True, target="error", early=False, complete=True, previous=i % 4,
                         spot=i % 7, ore=i % 5, monthly=(i % 3)-1, **check.sc.calendar_features(m)))
    return check.assign(data)


class PlanPriceReplay(unittest.TestCase):
    def test_month_end_even_after_market_close(self):
        spot = [("2024-10-31", 20.), ("2024-11-04", 22.), ("2024-11-29", 24.),
                ("2024-12-30", 40.), ("2024-12-31", 50.), ("2025-01-02", 60.)]
        end = check.nominal(spot, "2024-12-31 22:08")
        self.assertEqual(end["new_month"], "2024-11")
        self.assertAlmostEqual(end["monthly"], 100*np.log(23/20))
        self.assertEqual(check.nominal(spot, "2025-01-26")["new_month"], "2024-12")
        self.assertEqual(check.nominal(spot, "2025-01-26", delay=2)["new_month"], "2024-11")
        altered = [(d, p*3 if d >= "2024-12-01" else p) for d, p in spot]
        self.assertEqual(end, check.nominal(altered, "2024-12-31 22:08"))

    def test_missing_complete_month_must_not_be_interpolated(self):
        with self.assertRaises(ValueError):
            check.nominal([("2024-10-31", 20.), ("2024-12-31", 25.)], "2025-01-05")

    def test_exclude_same_calendar_day_from_training(self):
        rows = synthetic()
        before = check.replay(rows)
        self.assertEqual(before[0]["trained"], 8)
        self.assertEqual(before[0]["month"], rows[9]["month"])
        self.assertLess(before[0]["last"][:10], before[0]["issue"][:10])
        for r in rows[8:]:
            r["y"] += 500
        after = check.replay(rows)
        for old, new in zip(before[:5], after[:5], strict=True):
            self.assertEqual(old["augmented"], new["augmented"])

    def test_frozen_parameters_with_new_inputs(self):
        rows = synthetic()
        before = check.replay(rows, "locked")
        self.assertEqual(len({r["training"] for r in before}), 1)
        for r in rows[-6:]:
            r["y"] += 500
        after = check.replay(rows, "locked")
        self.assertEqual([r["augmented"] for r in before], [r["augmented"] for r in after])
        self.assertTrue(all(r["trained"] == 8 for r in check.replay(rows, "rolling")))

    def test_range_updates_target_and_lag_together(self):
        rows = synthetic()
        rows[1].update(point=False, low=0., high=4.)
        a, b = [check.assign(rows, {rows[1]["month"]: edge}) for edge in ("low", "high")]
        self.assertEqual(b[1]["y"]-a[1]["y"], -4.)
        self.assertEqual(b[2]["prior_error"]-a[2]["prior_error"], -4.)

    def test_exact_affine_line_and_repeated_price(self):
        x = np.array([1., 2., 2., 4., 6.])
        v = check.ceiling(x, 2.5*x-1.)
        self.assertAlmostEqual(v["mae_floor"], 0.)
        self.assertAlmostEqual(v["rmse_floor"], 0.)
        z = check.ceiling(x, np.array([1., 3., 2., 4., 6.]))
        self.assertAlmostEqual(z["mae_floor"], .2)

    def test_portable_dates_and_scores(self):
        v = check.validate(read(check.OUT))
        v["clock"][-2]["new_month"] = "2025-01"
        with self.assertRaises(ValueError):
            check.validate(v)


if __name__ == "__main__":
    unittest.main()
