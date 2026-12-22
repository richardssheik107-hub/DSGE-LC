"""Section 142. Portable checks. No commercial observations or local paths required."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.optimize import lsq_linear

from scripts.lc_evidence import winter_output as wo

geo, src = wo.geo, wo.src


class CalendarTests(unittest.TestCase):
    def test_shifted_holidays_and_leap_year(self):
        self.assertEqual([src.holiday_counts(y) for y in src.DATES], [[7, 0, 0], [0, 8, 0], [4, 4, 0]])
        self.assertEqual(src.days("2024-02"), 29)
        self.assertEqual(src.days("2025-02"), 28)
        self.assertEqual([src.LEVELS[i+1] for i in geo.WINDOW.argmax(0)], src.WINTER)

    def test_print_rounding_and_day_normalization(self):
        a = src.transitions([1200, 1150], [50, 51], [31, 28])
        self.assertEqual((a["tonnes"], a["daily"], a["survey"]), ("-", "+", "?"))
        self.assertEqual(src.transitions([1000, 1010], [50, 52], [31, 31])["tonnes"], "?")
        with self.assertRaises(ValueError):
            src.transitions([125, 0], [20, 30], [31, 28])

    def test_log_mean_handles_equal_totals(self):
        q = np.array([[3., 6., 1.], [4., 5., 1.], [8., 6., 1.]])
        x = wo.log_components(q)
        np.testing.assert_allclose(x[0], [.1, -.1, 0.], atol=1.e-14)
        np.testing.assert_allclose(x.sum(1), np.log([1., 1.5]), atol=1.e-14)
        with self.assertRaises(ValueError):
            wo.log_components(q-q[0])

    def test_partition_independently(self):
        rng = np.random.default_rng(521)
        x, h = rng.normal(size=(2, 11, 4))
        q, p = x.sum(1), h.sum(1)
        i = np.array([7, 8, 9])
        j = np.r_[0:7, 10]
        a = wo.partitions(x, h)
        wo.check_partition(a, dict(pq=np.corrcoef(p, q)[0, 1]), "monthly")
        self.assertAlmostEqual(a["within"]["pp"], p[i].var()*3/(p.var()*11))
        self.assertAlmostEqual(a["between"]["qq"], (q[i].mean()-q[j].mean())**2*24/121/q.var())
        den = np.sqrt(wo.center(q)@wo.center(q))*np.sqrt(wo.center(p)@wo.center(p))
        self.assertAlmostEqual(a["winter"]["pq"], wo.center(q)[i]@wo.center(p)[i]/den)
        np.testing.assert_allclose(a["full"]["price_terms"], h.T@wo.center(q)/den)

    def test_month_clock_uses_nominal_legs(self):
        a = np.ones((11, 4))
        a[:, -1] = -100.
        a[7:10, 2] = -2.
        z = wo.offsets(a)
        self.assertEqual(z["winter"]["offset"], 1.)
        self.assertEqual(z["other"]["offset"], 0.)
        self.assertEqual(z["winter"]["opposed"], 3)


class GeometryTests(unittest.TestCase):
    def test_an_arbitrary_level_shift_affects_adjacent_changes(self):
        a = np.array([.04, -.25, .14])
        self.assertTrue(np.allclose(geo.LEVEL@a, np.r_[np.zeros(7), .04, -.29, .39, -.14]))
        q = np.arange(1., 12.)
        for key, b in geo.DESIGNS.items():
            c = geo.projection(key)
            np.testing.assert_allclose(c@q, geo.subtract(q, key), atol=1.e-13)
            np.testing.assert_allclose(c@(q+7.+b@a[:b.shape[1]]), c@q, atol=1.e-13)
        self.assertFalse(np.allclose(geo.projection("q1_changes")@geo.LEVEL[:, 2], 0.))

    def test_known_support_vs_simplex(self):
        m = np.array([[1., .5], [4., -1.], [.1, 0.]])
        s = geo.support(m)
        self.assertAlmostEqual(s["slope"], 2.)
        self.assertAlmostEqual(s["cap"], 2.+geo.GUARD)
        self.assertAlmostEqual(s["weight"], 2./3.)
        z = np.random.default_rng(4).dirichlet([1., 1., 1.], 90)@m
        self.assertTrue(np.all(z[:, 0]+2*z[:, 1] < s["cap"]))
        with self.assertRaises(ValueError):
            geo.support(np.array([[.01, 1.], [1., -.5]]))

    def test_all_box_faces(self):
        # Independent numerical solver; do not rely on a sampled grid minimum.
        rng = np.random.default_rng(2008)
        for _ in range(15):
            b, y = rng.normal(size=(8, 2)), rng.normal(size=8)
            u = np.array([.11, .23])
            a = geo.box_solution(b, y, u)
            s = lsq_linear(b, -y, bounds=(np.zeros(2), u), tol=1.e-14)
            self.assertAlmostEqual(np.linalg.norm(b@a+y)**2, 2*s.cost, places=11)

    def test_weighted_route_losses_and_rounding(self):
        rng = np.random.default_rng(202512)
        p = wo.center(rng.normal(size=11))
        levels = rng.uniform(50., 350., (12, 3))
        days = np.array([src.days(t) for t in src.LEVELS])
        q = wo.center(np.diff(np.log(levels.sum(1)/days)))
        s = dict(slope=1.5, cap=1.)
        t = geo.holiday(p, q, levels.sum(1), s)
        for rnd in [0., 5.]:
            for _ in range(100):
                loss = np.zeros_like(levels)
                loss[8:10] = rng.uniform(0., 4., (2, 3))
                shifted = (levels+rng.uniform(-rnd, rnd, levels.shape))/(days[:, None]-loss)
                z = wo.center(np.diff(np.log(shifted.sum(1))))
                calc = geo.score(p, z, s)
                self.assertGreaterEqual(calc["gap"]+1.e-10, t["lower_rounded" if rnd else "gap"])

    def test_conditional_upper_and_rejection(self):
        # q,p pair attainable, relative volume too dispersed. Corrupt the certificate.
        e = np.array([[1., .2, 1.], [1., -.2, 2.], [2., .2, 3.]])
        x = np.tile(e, (119, 1))
        target = [1.25, .1, 5.]
        v = geo.exact(x, target)
        name = geo.mix.CASES[0]
        self.assertIn("w", v[name]["price_output"])
        self.assertIn("separator", v[name]["plus_routes"])
        self.assertAlmostEqual(v[name]["upper_relative"]["squared"], 1.75, places=7)
        v[name]["upper_relative"]["squared"] += .001
        with self.assertRaises(ValueError):
            geo.exact(x, target, v)


class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = wo.validate(wo.read(wo.OUT))

    def test_aggregate_evidence(self):
        v = self.v
        self.assertEqual(v["offsets"]["winter"]["opposed_months"], ["2025-01", "2025-02"])
        for basis in ["real", "nominal"]:
            self.assertEqual(v["clocks"][basis]["monthly"]["by_month"], [9, 8, 0])
        z = v["parts"]["monthly"]
        self.assertAlmostEqual(z["winter"]["qq"], .58805, places=5)
        self.assertLess(z["within"]["pp"], .004)
        self.assertLess(z["within"]["pq"], 0.)
        self.assertAlmostEqual(z["within"]["pp"], v["clocks"]["real"]["within_pp"][-1])
        self.assertEqual(v["seasons"]["2025"]["direction"]["2025-02"]["daily"], "+++")
        self.assertIsNone(v["seasons"]["2023"]["march"])

    def test_pre_month_conflict_reverses_after_unit_conversion(self):
        b = self.v["clock"][1]
        self.assertGreater(b["early_pct"], 0.)
        self.assertLess(b["late_pct"], 0.)
        self.assertGreater(b["late_daily_pct"], 0.)
        self.assertEqual(b["strict_between_dates"], 0)
        self.assertEqual(self.v["forecasts"]["monthly"]["comparison"]["late"]["release"]["signs"], 2)
        self.assertEqual(self.v["forecasts"]["intensity"]["comparison"]["late"]["release"]["signs"], 3)

    def test_published_bounds_and_followups(self):
        g = self.v["geometry"]
        lower = [v["holiday"]["lower_rounded"] for v in g["whole"]["price_clocks"]]
        self.assertGreater(min(lower), .04)
        other = []
        for key, r in g.items():
            for a in r["price_clocks"]:
                for flow in wo.FLOWS:
                    if a[flow]["gap"] > geo.TOL:
                        continue
                    other.append((key, a["session"], flow))
                    for case in a[flow]["proof"].values():
                        self.assertIn("w", case["price_output"])
                        self.assertIn("separator", case["plus_routes"])
                        self.assertLess(case["upper_relative"]["squared"], a["Hr"]**2)
        self.assertEqual(other, [("q1_levels", i, "intensity") for i in (1, 2, 3)]+
                         [("q1_levels", 10, "monthly")])

    def test_tampered_source_and_partition(self):
        v = deepcopy(self.v)
        v["sources"]["ruifu"]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            wo.validate(v)
        block = deepcopy(self.v["parts"]["monthly"])
        block["within"]["price_terms"][1] += .01
        with self.assertRaises(ValueError):
            wo.check_partition(block, block["full"], "monthly")


if __name__ == "__main__":
    unittest.main()
