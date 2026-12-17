"""Public synthetic fixtures; original tapes never enter the test suite."""
import unittest
from datetime import date, timedelta
from math import nan
from unittest.mock import patch

from scripts.lc_evidence import contract_audit as ca


def calendar():
    start = date(2023, 12, 1)
    stop = date(2025, 9, 30)
    for j in range((stop - start).days + 1):
        yield (start + timedelta(days=j)).isoformat()


def bar(price, qty):
    return dict(open=price, close=price, high=price + 5, low=price - 5, vol=qty)


class ContractAuditTests(unittest.TestCase):
    def test_tie_break_and_rollover(self):
        # Delivery 10 Jan, target 11 Dec. A calendar tie selects 10 Dec.
        cal = [d for d in calendar() if d != "2023-12-11"]
        pairs = list(ca.calendar_pairs(cal))
        self.assertEqual(len(pairs), 42)
        self.assertEqual(pairs[0], ("LC2401", "2023-12", "10th", "2024-01-10", "2023-12-10"))
        self.assertEqual(pairs[1], ("LC2401", "2023-12", "30d", "2024-01-10", "2023-12-10"))
        self.assertEqual(pairs[-1][:3], ("LC2509", "2025-08", "30d"))

    def test_no_backfill_across_calendar_hole(self):
        cal = [d for d in calendar() if not "2023-12-08" <= d <= "2023-12-14"]
        pairs = list(ca.calendar_pairs(cal))
        self.assertEqual(pairs[1][-1], "")
        self.assertEqual(pairs[0][-1], "2023-12-17")
        with self.assertRaises(ValueError):
            list(ca.calendar_pairs(cal[:9]))

    def test_trade_only_aggregation(self):
        self.assertEqual(ca.aggregate([bar(111, 1), bar(1, 0), bar(100, 3), bar(2000, 0)]),
                         dict(open_price=111, close_price=100, high_price=116, low_price=95, volume=4))
        with self.assertRaises(ValueError):
            ca.aggregate([bar(1, 0)])

    def test_opposite_and_touching_zero_are_distinct(self):
        panel = [
            dict(contract="LC2401", method="10th", date="1", close_basis=2, settle_basis=-1),
            dict(contract="LC2401", method="30d", date="2", close_basis=-3, settle_basis=0),
            dict(contract="LC2402", method="10th", date="3", close_basis=1, settle_basis=0),
            dict(contract="LC2402", method="30d", date="3", close_basis=1, settle_basis=0),
            dict(contract="LC2403", method="10th", date="4", close_basis=-1, settle_basis=3),
        ]
        out = ca.compare_tenors(panel)
        self.assertEqual(out["common_contracts"], 2)
        self.assertEqual(out["same_quote_date"], 1)
        self.assertEqual(out["close_basis"], dict(opposite=1, zero_vs_nonzero=0))
        self.assertEqual(out["settle_basis"], dict(opposite=0, zero_vs_nonzero=1))
        with self.assertRaises(ValueError):
            ca.compare_tenors(panel + [panel[0]])
        with self.assertRaises(ValueError):
            ca.sign(nan)

    def test_intraday_rejects_changed_manifest_before_reading_tape(self):
        with patch.object(ca, "digest", return_value="unverified"), patch.object(ca, "rows") as loads:
            with self.assertRaisesRegex(ValueError, "register"):
                ca.intraday(".", "manifest", {}, [])
            loads.assert_not_called()


if __name__ == "__main__":
    unittest.main()
