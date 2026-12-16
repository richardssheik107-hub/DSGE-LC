"""The three holiday omissions remain missing in the official-only panel."""

import importlib.util
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"
SPEC = importlib.util.spec_from_file_location("spring_calendar", LIB / "spring_calendar.py")
m = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(LIB))
try:
    SPEC.loader.exec_module(m)
finally:
    sys.path.pop(0)


class HolidayChecks(unittest.TestCase):
    def test_public_evidence_with_no_licensed_levels(self):
        r = m.verify()
        self.assertFalse(r["raw_archive_and_private_dates_checked"])
        self.assertEqual((r["official_pages"], r["reverse_checks"], r["derived_only"]), (102, 196, 6))
        _n, cases, rows = m.public_quotes()
        self.assertEqual(len(rows), 35)
        self.assertEqual(sum(row["direct_aux_cny_t"] is not None for row in rows), 32)
        self.assertEqual([v["price_cny_t"] for v in cases], [215.4, 1084.9, 227.8, 782.1, 454.0, 1021.1])
        self.assertEqual(sum(r["explicit_advice"] for r in cases), 2)
        self.assertAlmostEqual(max(row["max_incremental_rounding_cny_t"] for row in rows), 3.16 / 30)

    def test_timing_cpi_lag_and_no_backfill(self):
        record = m.load()
        strict = m.mapping(record)
        extended = m.mapping(m.schedule(record))
        self.assertEqual(strict, m.mapping(record))
        self.assertEqual(
            {r: extended[r] for r in strict if strict[r] != extended[r]},
            {
                "issue_2023-01_3": "2023-02-14",
                "issue_2024-02_2": "2024-03-04",
                "issue_2025-01_3": "2025-02-14",
            },
        )
        totals, dates = m.date_audit()
        lookup = {(v["series"], v["report_hold_days"], v["field"]): v for v in totals}
        a = lookup["published", 0, "PQUM"]
        b = lookup["supplement", 0, "PQUM"]
        self.assertEqual(
            [a["eventually"], b["eventually"], a["at_next_month_end"], b["at_next_month_end"]],
            [27, 32, 4, 4],
        )
        self.assertEqual((lookup["supplement", 7, "PQUM"]["at_next_month_end"], b["by_day_15"]), (3, 2))
        x = next(v for v in dates if not v["report_hold_days"] and v["month"] == "2024-02")
        self.assertEqual(
            (x["published_M"], x["supplement_complete"], x["supplement_M"], x["supplement_PQUM"]),
            ("", "2024-03-04", "2024-03-09", "2024-06-27"),
        )
        self.assertEqual(sum(r["changed_M"] for r in dates), 2 * 6)
        self.assertEqual(sum(r["changed_joint"] for r in dates), 2 * 5)

    def test_bounds_cover_all_rounded_pairs_and_reject_bad_signs(self):
        for row in m.read_csv(m.QUOTE):
            price, delta, rate = (row[k] for k in ("price_cny_t", "change_cny_t", "pct"))
            q, lo, hi, narrow_l, narrow_h = m.inverse(price, delta, rate)
            self.assertEqual(hi - lo, F("0.2"))
            self.assertEqual(q, F(price) - F(delta))
            self.assertTrue(lo <= narrow_l <= q <= narrow_h <= hi)
            for z in (narrow_l, narrow_h):
                a = F(1, 20)
                lower = max(F(delta) - a, F(price) - a - z, (F(rate) - a) * z / 100)
                upper = min(F(delta) + a, F(price) + a - z, (F(rate) + a) * z / 100)
                self.assertLessEqual(lower, upper)
        for args in [("221.1", "-5.7", "2.6"), ("245.1", "17.31", "7.6"), ("10", "11", "1")]:
            with self.assertRaises(ValueError):
                m.inverse(*args)
