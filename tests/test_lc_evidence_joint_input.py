import unittest

from scripts.lc_evidence import joint_input as ji


class InputsTest(unittest.TestCase):
    def test_schedule(self):
        durations = list(ji.clocks())
        self.assertEqual(len(durations), 13)
        self.assertEqual(ji.difference("2022-07", "2023-12"), 17)
        self.assertEqual(ji.difference("2022-10", "2023-12"), 14)
        self.assertEqual(sorted({x["R"] for x in durations if x["commission"] == "2023-12"}), [6, 9])
        self.assertEqual(ji.count(), 4992)

    def test_intervals(self):
        p = ji.room(100.0, 50.0, (100.0, 105.0), (0.5, 0.6), (8.0, 10.0))
        self.assertEqual(p["sign"], "mixed")
        self.assertAlmostEqual(p["max_room"], 25.0)
        self.assertAlmostEqual(p["infimum_room"], 50.0 - 1.5 * 210.0 / 4)
        self.assertAlmostEqual(p["T_required_best"], 5.0)
        self.assertEqual(ji.room(100, 100, (10, 10), (0.93, 0.93), (4, 4))["sign"], "none")
        self.assertEqual(ji.room(100, 5, (5, 5), (0.4, 0.5), (12, 12))["sign"], "all")
        bad = ji.room(100.0, 97.0, (100.0, 100.0), (0.5, 0.6), (8.0, 10.0))
        self.assertIsNone(bad["gas_only_outer_cap_if_positive"])
        self.assertGreater(bad["minimum_offset_per_t_lc"], 0)

    def test_unobserved_threshold(self):
        a = {
            "weight_missing": 1.0,
            "total_weight": 4.0,
            "resource_before_missing": 150,
            "A_low": 100.0,
            "u_all_high": 0.50,
        }
        self.assertAlmostEqual(ji.missing_cutoff(a, 10), 30.0)
        a["weight_missing"] = 0.0
        self.assertIsNone(ji.missing_cutoff(a, 20))

    def test_unequal_dates(self):
        g = ji.services(0.99, 0.03, 14, 6, False)
        h = ji.services(0.99, 0.03, 14, 9, False)
        self.assertLess(h[0], g[0])
        self.assertEqual(g[1], h[1])
        x = ji.verify()
        self.assertEqual(
            sum(row["complete_n"] for row in x["aggregates"] if row["period"] == "post_q3"), 22
        )
        self.assertFalse(x["gas_price_observed"])
