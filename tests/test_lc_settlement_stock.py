"""Portable tests of the conditions, separate from PDF extraction."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import settlement_stock as s


class TestSettlementStock(unittest.TestCase):
    def test_dash_and_midpoint_are_different(self):
        table = {"2018": [0, 0, 20, 20, 20, 20],
                 "2019": [0, 0, 80, 50, 80, 50],
                 "2020H1": [2, 1, None, 30.01, 2, 31.01]}
        result = s.weihua(table)
        self.assertAlmostEqual(result["max_implied_2020h1_toll_output_t"], .01)
        self.assertEqual(result["closing_2019_if_no_opening_t"], [29.995, 30.01])
        table["2019"][4] = 81
        with self.assertRaises(ValueError):
            s.weihua(table)

    def test_same_balance_two_locations(self):
        # These perturbed quantities are strictly inside all reported rounding boxes.
        q19, v19, v20 = 7878.644, 7243.017, 635.627
        self.assertAlmostEqual(q19-v19, v20)
        self.assertEqual(round(q19 + 3254.52, 2), 11133.16)
        self.assertEqual(round(v19 + 2529.4, 2), 9772.42)
        self.assertEqual(round(v20 + 2272.99, 2), 2908.62)
        for onsite, moved in [(v20, 0), (0, v20)]:
            self.assertAlmostEqual(onsite + moved, q19 - v19)

    def test_days_lower_bound(self):
        wh = s.read(s.OUT)["weihua"]
        values = []
        for x in range(10001):
            d = x / 100
            errors = [635.61 - d * (7878.645 - 3265.075) / 365,
                      d * (7878.635/365 - .01/182) - 635.635]
            values.append(max(errors))
        bound = wh["fixed_days_minimax_net_error_t"]
        self.assertGreaterEqual(min(values), bound - 1e-5)
        self.assertLess(min(values) - bound, .2)

    def test_scope_switch_and_unchanged_scope(self):
        r = s.read(s.OUT)["fangyuan"]
        self.assertTrue(r["implied_opening_own_t_if_switch"][0] < 7.93 <
                        r["implied_opening_own_t_if_switch"][1])
        self.assertAlmostEqual(7.93 + 4344.13 - 4262.76, 89.30)
        self.assertAlmostEqual(56 + 4344.13 - 4262.76 - 48.07, 89.30)
        self.assertAlmostEqual(56 + 5359.88 - 4262.76 - 1063.82, 89.30)
        self.assertGreater(r["min_2024_scope_difference_share"], .85)
        self.assertLess(r["min_2024_scope_difference_share"], 48.07/56)

    def test_yoy_intervals(self):
        lo, hi = s.backsolve(56, -84.99)
        self.assertLess(lo, 373)
        self.assertGreater(hi, 373)
        with self.assertRaises(ValueError):
            s.backsolve(56, -100)

    def test_trade_control_is_not_warehousing(self):
        tr = s.trade([250, 570, 62, 240, 270])
        self.assertEqual(tr["uncontrolled_t"], 1082)
        self.assertEqual(tr["possible_warehouse_throughput_t"], [0, 632])
        self.assertEqual(tr["possible_own_warehouse_throughput_t"], [0, 60])
        with self.assertRaises(ValueError):
            s.trade([250, 569, 62, 240, 270])

    def test_receipt_and_source_guard(self):
        ref = s.validate(s.read(s.OUT))
        changed = deepcopy(ref)
        changed["plan"]["identify_free_or_transferred_inventory"] = True
        with self.assertRaises(ValueError):
            s.validate(changed)
        with self.assertRaises(ValueError):
            s.source.confirm("库存", "synthetic", 1, ["控制权"])


if __name__ == "__main__":
    unittest.main()
