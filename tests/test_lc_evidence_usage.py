from unittest import TestCase

from scripts.lc_evidence import usage as u


class MaterialInputs(TestCase):
    def test_sources(self):
        r = u.build()
        self.assertEqual(r["files"], 6)
        self.assertEqual(r["physical_product_years"], 15)
        self.assertEqual(r["hydroxide_product_years"], 4)
        self.assertEqual(set(r["direct_LC_ranges"]), {"ordinary", "LFP", "LCO", "LMO"})
        self.assertFalse(r["observes_C"] or r["national_calibration"] or r["true_monthly_demand"])

    def test_plant(self):
        items, cond = u.firm_rows()
        self.assertAlmostEqual(items[2]["ratio"], 30751.63 / (123064.68 + 909.10))
        self.assertAlmostEqual(cond[2]["available_addition"], 32519.9 + 296.09)
        self.assertNotEqual(cond[2]["available_addition"], 32519.9 + 498)
        self.assertGreater(min(x["added_over_use"] for x in cond), 1)
        self.assertLess(max(x["added_over_use"] for x in cond), 1.06)
        self.assertAlmostEqual(min(u.ranges(items)["ordinary"]), 596.16 / 1569.44)

    def test_joint_display_precision(self):
        self.assertTrue(u.matches_display(54.7, 120.29, 0.4548))
        self.assertFalse(u.matches_display(54.7, 120.29, 0.455))
        self.assertEqual(u.build()["outside_ratio_rounding_only"], [["high_nickel", 2020]])
        with self.assertRaises(ValueError):
            u.matches_display(0, 0, 0)
