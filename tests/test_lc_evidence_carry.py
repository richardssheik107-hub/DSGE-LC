"""Conditional inventory restrictions and option field isolation."""

import unittest

from scripts.lc_evidence import carry, underlying


class CarryChecks(unittest.TestCase):
    def test_dates_and_hurdle(self):
        self.assertEqual(carry.prior(["2025-01-02", "2025-01-03"], "2025-01-03"), "2025-01-02")
        with self.assertRaises(ValueError):
            carry.prior(["2025-01-03"], "2025-01-03")
        z = carry.diagnostic(101, 100, 0.99)
        self.assertEqual(z["basis"], -1)
        self.assertAlmostEqual(z["minimum_quote_error_bp"], 100)
        self.assertAlmostEqual(carry.diagnostic(90, 100, 1)["minimum_quote_error_bp"], 0)
        self.assertLess(carry.diagnostic(90, 100, 1)["minimum_signed_gap"], 0)
        with self.assertRaises(ValueError):
            carry.diagnostic(90, 0, 1)

    def test_floor_upper_bound_uses_all_months(self):
        data = [(5, 0), (12, 200), (15, 20)]
        self.assertEqual(carry.floor_bound(data, 0), (2, 0.5))
        self.assertEqual(carry.floor_bound(data, 20), (1, 7 / 17))
        self.assertEqual(carry.floor_bound(data, 200), (0, 0))

    def test_different_strikes_same_underlying(self):
        a = {k: "90" for k in underlying.PLAN["fields"]}
        a.update(TradingDate="2025-09-29", Symbol="LC2511-P-50000", SettlePrice="500", TradingMargin="100")
        b = dict(a, Symbol="LC2511-C-50000", SettlePrice="100")
        panel, n, late = underlying.collect([a, b, dict(b, TradingDate="2025-10-08")])
        self.assertEqual((n, late, len(panel)), (2, 1, 1))
        bars = {
            ("LC2511", "2025-09-29"): dict(
                dict.fromkeys(underlying.PLAN["fields"].values(), "90"), settlement_flag="in_range"
            )
        }
        self.assertEqual(underlying.reconcile(panel, bars, set())[1]["all_fields_identical"], 1)
        panel, _, _ = underlying.collect([a, dict(b, UnderlyingSettlePrice="99")])
        self.assertEqual(underlying.reconcile(panel, bars, set())[1]["multiple_versions"], 1)
        self.assertEqual(underlying.reconcile(panel, bars, set())[1]["all_fields_identical"], 0)
        with self.assertRaises(ValueError):
            underlying.collect([a, a])

    def test_portable_counts(self):
        r = carry.verify()
        self.assertEqual(
            [r[k]["n"] for k in ["fixed_rows", "distinct_fixed", "band_available", "band_clean"]],
            [41, 39, 166, 164],
        )
        self.assertEqual(r["options"]["original_pairs_seen"], 0)
        self.assertEqual(r["options"]["contract_days"], 2315)
        self.assertFalse(r["official_exchange_history_verified"])
        self.assertFalse(r["model_rejected"])
        a = r["fixed_floor_sensitivity"]
        self.assertEqual(a["same_date_rows"], 35)
        self.assertEqual(a["bounds"]["tonnes"]["0"]["forced_zero"], 21)
        for b in a["bounds"].values():
            self.assertTrue(
                all(v["lower_bound_after_any_one_deletion"] <= v["min_relative_error"] for v in b.values())
            )
