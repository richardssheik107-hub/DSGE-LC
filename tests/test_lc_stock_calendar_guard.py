"""Synthetic shifts and signed normalized results. Nothing substitutes an omitted week."""
import unittest

from scripts.lc_evidence import stock_calendar_guard as g


class CalendarGuardTest(unittest.TestCase):
    def test_signed(self):
        v = g.validate(g.read(g.OUT))
        self.assertEqual(v["calendar"]["change_vs_month"], [6,-1])
        one,two = v["cases"]
        self.assertAlmostEqual(one["extra_over_week"], 1.21959924)
        self.assertAlmostEqual(two["extra_over_week"], .84733344)
        self.assertAlmostEqual(two["prior_missing_over_peak"], 1.03071685)
        self.assertFalse(two["nearest_not_ruled_out"])

    def test_exhaustive_day_and_gap(self):
        # Synthetic integer ledgers. d=Feb 1, t=unseen week's output.
        for w in (1, 5, 9):
            for combined in (1, 3, 12):
                for net in range(-4,15):
                    s = g.condition(net+.99, w, max(w, 8), combined, 1, 1)
                    for k,bonus in [("prior",w), ("nearest",0)]:
                        days = [d for d in range(w+1) if d <= combined and bonus-d >= net]
                        self.assertEqual(s[k+"_not_ruled_out"],bool(days))
                        if days:
                            self.assertAlmostEqual(s[k+"_day_upper"],max(days))
                            self.assertGreaterEqual(combined-max(days)+1e-9,s[k+"_missing_required"])

    def test_corner_and_bad_inputs(self):
        # Required amount equals the whole week. No Feb 1 quantity can be spared.
        r = g.condition(10.99, 10., 10., 3., 1., 1.)
        self.assertEqual(r["prior_day_upper"],0.)
        self.assertEqual(r["prior_missing_required"],3.)
        self.assertIsNone(r["nearest_day_upper"])
        with self.assertRaises(ValueError):
            g.condition(10., 3., 2., 3., 1., 1.)


if __name__ == "__main__":
    unittest.main()
