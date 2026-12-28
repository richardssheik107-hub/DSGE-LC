import unittest
from datetime import date
from math import log, log1p
from pathlib import Path

from scripts.lc_evidence import dispatch_quote_pairs as pairs


class QuotePairsTests(unittest.TestCase):
    def test_natural_predecessor_survives_calendar_exclusion(self):
        self.assertEqual(len(pairs.DATES), 22)
        self.assertEqual(pairs.SMM_DATES, pairs.DATES[:13])
        self.assertNotIn("2025-04", pairs.DATES)
        self.assertEqual(pairs._previous("2025-05"), "2025-04")
        self.assertEqual(pairs._next_contract("2024-12"), "LC2501")

    def test_paired_substitution_shares_current_quote_and_deflator(self):
        first = (date(2025, 1, 15), 80.0, 90.0, 105.0, 120.0)
        last = (date(2025, 2, 17), 100.0, 130.0, 107.0, 140.0)
        dp = log(100 / 80) - log(107 / 105)
        basis = log(140 / 100)
        alt_dp, alt_basis = pairs._quoted(first, last, dp, basis)
        self.assertAlmostEqual(alt_dp, log(130 / 90) - log(107 / 105))
        self.assertAlmostEqual(alt_basis, log(140 / 130))
        self.assertAlmostEqual((alt_dp + alt_basis) - (dp + basis), -log(90 / 80))

    def test_equal_quotes_preserve_canonical_values(self):
        first = (date(2025, 1, 15), 80.0, 80.0, 105.0, 120.0)
        last = (date(2025, 2, 17), 100.0, 100.0, 107.0, 140.0)
        dp = log(100 / 80) - log(107 / 105)
        basis = log(140 / 100)
        self.assertEqual(pairs._quoted(first, last, dp, basis), (dp, basis))

    def test_required_wind_quote_can_neither_be_imputed_nor_shifted(self):
        strip = dict(day="2025-02-17", rank="10", code1="LC2503", spot="100",
                     wind="104", cpi="101", close1="103")
        market = dict(day="2025-02-17", rank="10", contract="LC2503", spot="100",
                      cpi="101", close="103")
        pairs._bar("2025-02", strip, market)
        with self.assertRaisesRegex(ValueError, "Missing wind"):
            pairs._bar("2025-02", dict(strip, wind=""), market)
        with self.assertRaisesRegex(ValueError, "tenth trading day"):
            pairs._bar("2025-02", strip, dict(market, day="2025-02-18"))
        with self.assertRaisesRegex(ValueError, "next-calendar-month contract"):
            pairs._bar("2025-02", dict(strip, code1="LC2504"), dict(market, contract="LC2504"))

    def test_smm_interval_conversion_and_day_order(self):
        previous = dict(actual_pct="1", half_pp="0.05", actual_sha256="sha",
                        actual_url="fixture", release="2025-02-01T09:00:00")
        current = dict(previous, actual_pct="-10.0", release="2025-03-01T09:00:00")
        day = date(2025, 2, 17)
        center, low, high = pairs._smm_change(previous, current, day)
        for actual, expected in zip((center, low, high), (-0.1, -0.1005, -0.0995), strict=True):
            self.assertAlmostEqual(actual, log1p(expected))
        with self.assertRaisesRegex(ValueError, "current actual after quote day"):
            pairs._smm_change(previous, dict(current, release=day.isoformat()), day)
        with self.assertRaisesRegex(ValueError, "Missing signed SMM"):
            pairs._smm_change(previous, dict(current, actual_sha256=""), day)

    def test_load_rejects_unregistered_archive(self):
        with self.assertRaisesRegex(ValueError, "Signed editions only"):
            pairs.load(Path("."), "C")


if __name__ == "__main__":
    unittest.main()
