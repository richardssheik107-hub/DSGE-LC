"""Portable checks using the LC receipt and invented rows only."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/lc_phase1"))
try:
    import gfex_extra as lc
finally:
    sys.path.pop(0)


class FuturesInputs(unittest.TestCase):
    def test_public_receipt(self):
        check = lc.verify()
        self.assertEqual(check["market"]["bars"] - check["market"]["settlement_zero_missing"], 6107)
        self.assertEqual(check["warrants"]["overlap"], 277)
        self.assertEqual(check["pairs"]["strict_basis_sign_flip"], 2)
        self.assertFalse(check["direct_gfex_archive"])

    def test_price_quality(self):
        bar = dict(o=12, h=15, l=10, c=14, v=32, p=0, s="0.000")
        result = lc.quote(bar)
        self.assertIsNone(result["settlement_price"])
        self.assertEqual(result["settlement_raw"], 0)
        self.assertEqual(result["open_interest"], 0)
        high = lc.quote(dict(bar, s=17))
        self.assertEqual((high["settlement_flag"], high["settlement_price"]), ("outside_range", 17))
        self.assertEqual(lc.quote(dict(bar, s=14))["settlement_flag"], "in_range")
        for bad in (dict(v=-1), dict(s=-1), dict(c=16), dict(p=0.5)):
            with self.assertRaises(ValueError):
                lc.quote(dict(bar, **bad))

    def test_missing_flow_distinct_from_reported_zero(self):
        a, b, c = "2000-01-03", "2000-01-04", "2000-01-05"
        f = {b: dict(last=8, reg=1, logout=3, today=6, diff=-2),
             c: dict(last=6, reg=0, logout=6, today=0, diff=-6)}
        rows = lc.reconcile({a: (8, 1), b: (6, -2)}, f, [a, b, c])
        self.assertIsNone(rows[0]["registrations"])
        self.assertTrue(rows[1]["mirror"] and rows[1]["fx168"])
        self.assertFalse(rows[2]["fx168"])
        self.assertEqual((rows[2]["registrations"], rows[2]["total"]), (0, 0))

    def test_reject_disagreement_missing_day_and_unbalanced_change(self):
        a, b = "2000-01-03", "2000-01-04"
        row = dict(last=8, reg=1, logout=3, today=6, diff=-2)
        for totals, flows in [
            ({a: (8, 1), b: (7, -1)}, {b: row}),
            ({a: (8, 1)}, {}),
            ({a: (9, 1)}, {b: row}),
            ({a: (8, 1)}, {b: dict(row, reg=2)}),
        ]:
            with self.assertRaises(ValueError):
                lc.reconcile(totals, flows, [a, b])
