"""Check date alignment, support bounds and the two-price certificate."""
import unittest

import numpy as np

from scripts.lc_evidence import plan_vintages as v
from scripts.lc_evidence.record import read


def forecast(stamp):
    return dict(month="2025-01", issue=stamp, lo=-2., hi=0.)


class PlanVintages(unittest.TestCase):
    def test_order_and_post_outcome(self):
        rows = [forecast("2025-01-02 00:50"), forecast("2024-12-31 23:30")]
        self.assertEqual(v.chronology(rows, "2025-01-29 12:00"), (rows[1], rows[0]))
        with self.assertRaises(ValueError):
            v.chronology(rows, rows[0]["issue"])
        with self.assertRaises(ValueError):
            v.chronology(rows + rows, "2025-02-02 12:00")

    def test_another_month_does_not_count_as_a_revision(self):
        rows = [forecast("2025-01-02 13:30"), dict(forecast("2025-01-03 15:00"), month="2025-02")]
        with self.assertRaises(ValueError):
            v.chronology(rows, "2025-02-05 12:00")
        self.assertAlmostEqual(v.mid(rows[0]), np.log(.99))

    def test_known_forecast_is_held_fixed(self):
        x = np.array([-1., 1.])
        f = np.array([1., 11.])
        self.assertAlmostEqual(v.threshold(x, f, f, np.array([False, True])), 10.)
        self.assertAlmostEqual(v.threshold(x, f, f, np.array([True, True])), 5.)
        self.assertAlmostEqual(v.threshold(x, f-1, f+1, np.array([True, True])), 4.)
        self.assertEqual(v.threshold(-x, f, f, np.array([True, True])), 0.)

    def test_joint_can_require_more_than_either_alone(self):
        f = np.array([0., 8., 0.])
        ws = np.array([[1., 1., -2.], [-1., 1., 0.]])
        missing = np.array([True, True, False])
        r = v.joint_bound(ws, f, f, missing)
        self.assertAlmostEqual(r["pp"], 8.)
        self.assertAlmostEqual(r["weight"], .5)
        self.assertLess(max(v.threshold(w, f, f, missing) for w in ws), r["pp"])

    def test_same_outcome_and_changed_publication(self):
        rows = [dict(price=i, book=i, initial=i+1, first=.25*i, last=.75*i) for i in range(5)]
        d = v.split(rows, "price", ("first", "last"))
        self.assertAlmostEqual(d["total"], 1.)
        self.assertAlmostEqual(d["change"], .5)
        self.assertAlmostEqual(d["version"], 0.)

    def test_portable_digest_and_no_early_leak(self):
        report = v.validate(read(v.OUT))
        report["clock"][-1]["first_at"] = report["clock"][-1]["report_at"]
        with self.assertRaises(ValueError):
            v.validate(report)


if __name__ == "__main__":
    unittest.main()
