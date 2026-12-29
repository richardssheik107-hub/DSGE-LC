import unittest

from scripts.lc_evidence import dispatch_hours_recipes as audit


def point(*v):
    return tuple((x, x) for x in v)


class RecipeTests(unittest.TestCase):
    def test_bounds_and_parallel_planes(self):
        # The only solution is the corner (2, 1).
        p = [(-1, -1, -3), (1, 0, 2)]
        self.assertTrue(audit.feasible(p, 2, 1))
        self.assertFalse(audit.feasible(p, 1.99, 1))
        self.assertFalse(audit.feasible([(0, 1, 1), (0, -1, -2)], 4, 4))
        with self.assertRaises(ValueError):
            audit.feasible([(0, 1, float("nan"))], 1, 2)

    def test_joint_rejection_despite_adjacent_matches(self):
        panel = [point(10, 10, 100, 50), point(11, 10, 101, 50), point(12, 10, 104, 50)]
        r = audit.check_block(panel)
        self.assertEqual(r["local_rejections"], 0)
        self.assertFalse(r["fixed"])

    def test_arbitrary_common_cost_drops_out(self):
        data = [point(s, m, 3*s+100+k, 2*m+50+k) for s, m, k in
                [(10, 12, 8), (20, 12, 17), (20, 18, 3), (11, 11, 300)]]
        self.assertTrue(audit.check_block(data)["fixed"])
        self.assertFalse(audit.feasible(audit.constraints(data, False), 2.99, 100.))

    def test_route_specific_elasticity(self):
        panel = [point(10, 10, 100, 100), point(15, 15, 150, 100)]
        r = audit.check_block(panel)
        self.assertTrue(r["separate"])
        self.assertFalse(r["shared"])
        self.assertEqual(r["flexible_rejections"], 0)

    def test_allowance_on_both_days(self):
        a = ((9, 11), (10, 10), (100, 100), (100, 100))
        b = ((10, 12), (10, 10), (99, 99), (100, 100))
        self.assertEqual(audit.check_block([a, b])["opposite"], 0)
        self.assertTrue(audit.check_block([a, b])["shared"])

    def test_convert_before_averaging(self):
        a = audit.box([(10, 6, 20, 60, 70), (20, 8, 20, 60, 70)], 1)
        self.assertAlmostEqual(a[0][0], (9*5.99995+19*7.99995)/2)
        self.assertAlmostEqual(a[0][1], (11*6.00005+21*8.00005)/2)
        with self.assertRaises(ValueError):
            audit.box([(1, 6, 20, 60, 70)], 4)

    def test_information_cutoff(self):
        days = ["2021-03-09", "2021-03-10", "2021-03-11"]
        self.assertEqual(audit.dated(days, days[1]), days[0])
        with self.assertRaises(ValueError):
            audit.dated(["2021-02-28", days[1]], days[1])

    def test_lag_uses_same_outcomes(self):
        sample = [point(p, 10, 100+p, 100) for p in (10, 15, 11, 14)]
        now, lag = [audit.timing(sample, t) for t in (0, 1)]
        self.assertEqual((now["changes"], lag["changes"]), (2, 2))
        self.assertEqual((now["sc_opposite"], lag["sc_opposite"]), (0, 2))
        self.assertTrue(now["fixed"])
        self.assertFalse(lag["fixed"])

    def test_publication(self):
        data = audit.read(audit.PUBLIC)
        self.assertEqual(audit.verify(data)["id"], 913)
        data["aggregate"]["sections"]["month/last/4"]["fixed"] = False
        data["aggregate_sha256"] = audit.canonical(data["aggregate"])
        with self.assertRaises(ValueError):
            audit.verify(data)
