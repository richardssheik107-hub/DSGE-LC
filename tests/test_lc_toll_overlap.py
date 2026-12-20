import copy
import unittest

from scripts.lc_evidence import toll_overlap as d


class TestTollOverlap(unittest.TestCase):
    def test_sharp_intersection(self):
        for completed in (0, 10, 73, 100):
            lo, hi = d.overlap(100, 60, completed)
            possible = [k for k in range(101)
                        if min(k, 60-k, completed-k, 40-completed+k) >= 0]
            self.assertEqual([lo, hi], [min(possible), max(possible)])
        with self.assertRaises(ValueError):
            d.overlap(50, 51, 20)

    def test_partial_inclusion_cannot_lower_share(self):
        row = d.physical_test(1000, 400, .2)
        for toll in (400, 500, 850):
            for fraction in (0., .3, .8, 1.):
                total = 1000+(1-fraction)*toll
                self.assertGreaterEqual(toll/total, row["minimum_allowing_exclusion"])
        self.assertAlmostEqual(row["missing_non_toll_necessary_t"], 600)
        self.assertAlmostEqual(row["largest_linked_fraction"], .625)
        self.assertAlmostEqual(row["smallest_unmatched_t"], 150)
        self.assertAlmostEqual(250/(1000+250), row["ceiling"])

    def test_permissive_ceiling(self):
        z = d.physical_test(1000, 100, .35)
        self.assertEqual(z["largest_linked_fraction"], 1.)
        self.assertEqual(z["missing_non_toll_necessary_t"], 0.)
        with self.assertRaises(ValueError):
            d.physical_test(100, 50, 1.)

    def test_charge_is_not_delivery(self):
        lo, mid, hi = d.charge_volume(2830.99, 35.4)
        self.assertLess(lo, mid)
        self.assertLess(mid, hi)
        self.assertLess(hi, 800.)
        self.assertGreater(lo, 799.5)
        with self.assertRaises(ValueError):
            d.charge_volume(100., 0.)

    def test_tracked_units(self):
        x = d.validate(d.read(d.OUT))["summary"]
        z = x["contract"]
        self.assertAlmostEqual(z["assigned_pct"], 80000/1019)
        self.assertEqual(z["unallocated_to_swap_t"], 219)
        self.assertEqual(z["first_tranche_before_ore_months"], 2)
        self.assertEqual(z["december2021_from_this_ore_at_plant_t"], 0)
        self.assertAlmostEqual(z["direct_less_rate_reconstruction_wan"], .04)
        self.assertAlmostEqual(z["residual_at_113_yuan"], .0031)
        self.assertEqual(z["h1_on_site_if_timing_unverified_and_original_units_t"], [0., 800.])
        self.assertGreater(z["h1_overlap_if_rounded_and_same_time_t"][0], 579.5)
        self.assertLess(z["formula_t"][0], 1019.)
        self.assertGreater(z["formula_t"][-1], 1019.)
        self.assertGreater(z["versus_annual_uniform"], 6.0)
        panel = x["production"]
        self.assertEqual(panel["all45"], panel["supported16"])
        for stats in panel.values():
            self.assertGreater(stats["minimum_allowing_exclusion"], stats["ceiling"])
            self.assertGreater(stats["missing_non_toll_necessary_t"], 1179.)
            self.assertLess(stats["largest_linked_fraction"], .671)

    def test_inconsistent_total_and_modified_summary(self):
        before = d.read(d.OUT)
        changed = copy.deepcopy(before)
        changed["input"]["yearly"]["purchases"][1][1] += .5
        with self.assertRaises(ValueError):
            d.validate(changed)
        before["summary"]["production"]["all45"]["ceiling"] = .8
        with self.assertRaises(ValueError):
            d.validate(before)


if __name__ == "__main__":
    unittest.main()
