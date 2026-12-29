"""Synthetic checks of #824 outcome, support, and conditional regression math."""
from calendar import monthrange
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_placebo as placebo


def inputs():
    rng = np.random.default_rng(713)
    months = [f"{2020 + i // 12:04d}-{i % 12 + 1:02d}" for i in range(69)]
    days = np.array([monthrange(int(m[:4]), int(m[5:]))[1] for m in months])
    work = rng.integers(17, 23, size=69)
    spring = np.array([rng.integers(1, 9) if m[5:] in {"01", "02"} else 0 for m in months])
    calendar = {
        month: {"days": int(days[i]), "work": int(work[i]), "spring": int(spring[i])}
        for i, month in enumerate(months)
    }

    def level(growth):
        return np.exp(np.cumsum(growth))

    ore_growth = rng.normal(0, .14, size=69)
    lfp_growth = rng.normal(0, .12, size=69)
    route_growth = rng.normal(0, .015, size=69)
    route_growth[1:-1] += (-.65 * ore_growth[:-2] + .14 * ore_growth[2:]
                           + .25 * lfp_growth[:-2])
    cpi = level(rng.normal(0, .014, size=69))
    salt = days * level(rng.normal(0, .03, size=69))
    return {
        "month": np.asarray(months), "days": days, "p": cpi * level(rng.normal(0, .08, 69)),
        "cpi": cpi, "sc": salt * level(route_growth), "mica": salt / 2, "salt": salt,
        "lfp": days * level(lfp_growth), "install": days * level(rng.normal(0, .13, 69)),
        "ore": cpi * level(ore_growth),
    }, calendar


class IndustryPlaceboTest(unittest.TestCase):
    def test_recovers_simultaneous_lag_lead_and_negative_control(self):
        values, calendar = inputs()
        for end, n in ((55, 51), (69, 65)):
            with self.subTest(end=end):
                detail, summary = placebo.compare(values, calendar, end)
                self.assertEqual(summary["targets"], n)
                self.assertEqual(len(detail["target_months"]), n)
                primary = summary["cases"]["sc_salt"]["lfp"]["real"]
                full = primary["original"]
                self.assertEqual(full["status"], "ok")
                self.assertAlmostEqual(full["coefficients"]["lag_ore"], -.65, delta=.065)
                self.assertAlmostEqual(full["coefficients"]["lead_ore"], .14, delta=.065)
                self.assertLess(full["partial_correlations"]["lag_ore"], -.85)
                self.assertGreater(full["partial_correlations"]["lead_ore"], 0)
                self.assertTrue(full["passed"])
                self.assertTrue(primary["passed"])
                simple = primary["simple_shared_support"]
                self.assertEqual((full["columns"], simple["columns"]), (21, 20))
                self.assertEqual(simple["n"], full["n"])
                self.assertNotIn("lead_ore", simple["coefficients"])
                self.assertAlmostEqual(
                    simple["lag_ore_change_from_joint"]["coefficients"],
                    simple["coefficients"]["lag_ore"] - full["coefficients"]["lag_ore"],
                )
                secondary = summary["cases"]["relative"]["install"]["nominal"]
                self.assertEqual(secondary["original"]["status"], "ok")
                json.dumps((detail, summary), allow_nan=False)

    def test_splits_use_only_the_prefix_and_drop_all_incident_targets(self):
        values, calendar = inputs()
        broken = {key: value.copy() for key, value in values.items()}
        broken["month"][55:] = "MISSING"
        broken["ore"][55:] = np.nan
        detail, summary = placebo.compare(broken, calendar, 55)
        self.assertEqual((detail, summary), placebo.compare(values, calendar, 55))
        self.assertEqual(detail["target_months"][0], "2020-04")
        self.assertEqual(detail["target_months"][-1], "2024-06")
        self.assertEqual(detail["source_months"][-1][-1], "2024-07")
        self.assertEqual(detail["excluded_targets"]["2020Q1"], ["2020-04", "2020-05", "2020-06"])
        self.assertIn("2020-12", detail["excluded_targets"]["2021"])
        self.assertIn("2022-03", detail["excluded_targets"]["2021"])
        self.assertNotIn("2022-04", detail["excluded_targets"]["2021"])
        self.assertNotIn("2025", detail["excluded_targets"])
        self.assertIn("2025-04", placebo.compare(values, calendar, 69)[0]["target_months"])
        with self.assertRaises(ValueError):
            placebo.compare(broken, calendar, 69)

    def test_reports_rank_failure_without_substituting_a_fit(self):
        values, calendar = inputs()
        for month in calendar.values():
            month["work"], month["spring"] = month["days"], 0
        _, summary = placebo.compare(values, calendar, 55)
        primary = summary["cases"]["relative"]["lfp"]["real"]
        self.assertEqual(primary["original"]["status"], "rank_deficient")
        self.assertIsNone(primary["original"]["coefficients"])
        self.assertFalse(primary["passed"])

    def test_partial_correlation_equals_independent_residualization(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(70, 8))
        x[:, 7] += .8 * x[:, 6]
        y = .3 * x[:, 6] - .6 * x[:, 7] + rng.normal(size=70)
        x[:, 0] = 1
        fit = placebo._compare_fit(x, y)
        z = np.delete(x, 6, axis=1)
        rx = x[:, 6] - z @ np.linalg.lstsq(z, x[:, 6], rcond=None)[0]
        ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
        self.assertAlmostEqual(fit["partial_correlations"]["lag_ore"], np.corrcoef(rx, ry)[0, 1])
        self.assertFalse(fit["passed"])


if __name__ == "__main__":
    unittest.main()
