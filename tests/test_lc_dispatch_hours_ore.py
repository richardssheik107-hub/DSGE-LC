"""Synthetic checks of signed-block construction, coverage and disclosure."""
from decimal import Decimal
import unittest

from scripts.lc_evidence import dispatch_hours_ore as ore


class TestSameBlockOre(unittest.TestCase):
    def test_display_precision(self):
        self.assertEqual(ore.displayed("120.0"),
                         tuple(map(Decimal, ("119.5","120","120.5"))))
        self.assertEqual(ore.displayed("120.25"),
                         tuple(map(Decimal, ("120.245","120.25","120.255"))))
        self.assertEqual(ore.displayed("120.25", "1"), tuple(map(Decimal, ("119.25","120.25","121.25"))))
        with self.assertRaises(ValueError):
            ore.displayed("1", "2")

    def test_common_share_uses_each_block(self):
        # Aggregate potential imports cover all aggregate output. They
        # cannot compensate across blocks under the same-block hypothesis.
        b = ore.bound([20,190], [40,160])
        self.assertEqual(b["cap"], Decimal("0.5"))
        self.assertEqual(b["below_one"], 1)
        self.assertEqual(b["max_additional_t"], Decimal(20))
        self.assertEqual(ore.bound([40,160], [40,160])["cap"], 1)
        self.assertEqual(ore.bound([0], [40])["cap"], 0)
        self.assertLess(ore.bound([20,190], [40,160], "0.85")["cap"], b["cap"])
        with self.assertRaises(ValueError):
            ore.bound([20], [0])
        with self.assertRaises(ValueError):
            ore.bound([20,190], [40])

    def test_combined_block_and_sum_of_route_margins(self):
        trade = [dict(month=m, th_sc="20", th_mica="10", smm_lce_t="",
                      smm_issued="2025-03-06", plan_date="2025-01-06", day10="")
                 for m in ore.COMBINED]
        joint = dict(first="2025-01", last="2025-02", lce_t="30", lce_half_t="1")
        tables = dict(trade=trade, lumps=[joint])
        output = list(ore.frame(tables,*ore.COMBINED,"th"))
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["span"], ore.COMBINED)
        self.assertEqual(output[0]["ore"], (58,60,62))
        self.assertEqual(output[0]["customs"], (29,30,31))
        self.assertEqual(output[0]["timing"], {"plan":False,"day10":None})
        gap = ore.cohort(output)
        self.assertEqual(gap["months"], 2)
        self.assertEqual(gap["routes"]["ore"]["wide"]["1.0"]["cap"], Decimal(31)/58)
        with self.assertRaises(ValueError):
            list(ore.frame(tables,ore.COMBINED[1],ore.COMBINED[1],"th"))
        trade[0]["smm_lce_t"] = "10"
        with self.assertRaises(ValueError):
            list(ore.frame(tables,*ore.COMBINED,"th"))

    def test_conservative_floor_and_strict_clock(self):
        self.assertEqual(ore.floor_hundred(Decimal("299.999")), 200)
        self.assertEqual(ore.floor_hundred(Decimal("300")), 300)
        self.assertTrue(ore.prior_release("2025-02-01","2025-02-02"))
        self.assertFalse(ore.prior_release("2025-02-01","2025-02-01"))
        self.assertIsNone(ore.prior_release("", "2025-02-02"))

    def test_release_excludes_block_values_and_ratios(self):
        case = [dict(span=("2024-12",), customs=(200,201,202), sc=(300,301,302),
                     ore=(500,501,502), timing=dict(plan=False, day10=None))]
        report = {key:ore.cohort(case) for key in ("early","holdout","hc_holdout")}
        public = ore.aggregation(report)
        self.assertEqual(public["windows"]["early"]["routes"]["ore"],
                         {"cap_percent":40.4,"short_blocks":1})
        self.assertEqual(public["early_at_least_one_block_needs_lce_t_floor100"]["1.0"], 200)
        encoded = ore.json.dumps(public)
        for private_key in ("2024-12","ratios","max_additional_t","span","customs"):
            self.assertNotIn(private_key, encoded)


if __name__ == "__main__":
    unittest.main()
