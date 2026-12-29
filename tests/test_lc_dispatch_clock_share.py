import unittest

from scripts.lc_evidence import dispatch_clock_share as share


class DispatchClockShareTest(unittest.TestCase):
    def test_common_fraction_uses_tightest_month(self):
        result = share.common_fraction(.15, .10, .60, .15, [.50, .55], [.51, .56])
        self.assertAlmostEqual(result["common_flex_upper"], .15/.55)
        self.assertAlmostEqual(result["exact_spot_theta"][0], .15/.51)
        self.assertFalse(result["exact_spot_common_possible"])
        self.assertAlmostEqual(result["unrestricted_c_plus_n"], .70)

    def test_extra_shadow_floor(self):
        result = share.common_fraction(.15, .10, .60, .15, [.50, .55], [.51, .56])
        self.assertAlmostEqual(result["contract_floor_if_valued_at_least_spot"], .40)
        self.assertAlmostEqual(result["labor_ceiling_if_both_valued_at_least_spot"], .30)
        self.assertAlmostEqual(result["original_contract_shadow_over_spot_upper"], .25)
        self.assertAlmostEqual(result["original_both_floors_favourable_quote_factor"], 2.2)

    def test_overlapping_exact_spot_bands_are_possible(self):
        result = share.common_fraction(.15, .10, .60, .15, [.50, .51], [.55, .56])
        self.assertTrue(result["exact_spot_common_possible"])
        self.assertLessEqual(*result["exact_spot_theta"])

    def test_reversed_or_nonpositive_values_raise(self):
        for lower, upper in (([.51], [.50]), ([0.], [.50]), ([.51], [float("inf")])):
            with self.subTest(lower=lower, upper=upper), self.assertRaises(ValueError):
                share.common_fraction(.15, .10, .60, .15, lower, upper)

    def test_factors_allow_at_least_one_branch_per_month(self):
        panel = {
            "month1": dict(min_implied_s_no_urgency=.30, min_implied_s=.33),
            "month2": dict(min_implied_s_no_urgency=.36, min_implied_s=.39),
        }
        grid = dict(joint=[1, 2, 2.4, 3], each=[1.25, 1.5])
        summary = share.tolerance(.15, panel, grid)
        self.assertEqual(summary["zero_charge"]["joint_counts"], [0, 1, 2, 2])
        self.assertEqual(summary["original_charge_ratio"]["joint_counts"], [0, 0, 1, 2])
        self.assertEqual(summary["original_charge_ratio"]["each_counts"], [0, 1])
        low, high = summary["zero_charge"]["first_all_joint_required"]
        for exact, scaled in zip((low, high), summary["zero_charge"]["first_all_each_required"],
                                 strict=True):
            self.assertAlmostEqual(exact, scaled**2)


if __name__ == "__main__":
    unittest.main()
