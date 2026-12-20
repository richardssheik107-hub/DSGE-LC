import itertools
import unittest

import numpy as np

from scripts.lc_evidence import custody_review as cr


class TestCustodyReview(unittest.TestCase):
    def test_vintage_conservation_for_one_order(self):
        for case in cr.bc.designs():
            x, a = 5., .79
            t = cr.vintage(case, 0., 0., x, a)
            u = cr.vintage(case, 0., x, 0., a)
            v = cr.vintage(case, x, 0., 0., a)
            self.assertAlmostEqual(t["held"], u["initial"])
            self.assertAlmostEqual(u["held"], v["initial"])
            self.assertAlmostEqual(u["old"], a*t["two"])
            self.assertAlmostEqual((1-case["second"])*x, a*t["one"]+u["ordinary"])
            self.assertAlmostEqual(case["second"]*x, a**2*t["two"]+a*u["one"]+v["ordinary"])
            self.assertEqual(v["held"], 0.)
            self.assertEqual(t["ordinary"], 0.)

    def test_off_anchor_order_identity_and_survival_fee(self):
        for r in (0., .5, 1.):
            case = dict(next(cr.bc.designs()), advance=.25, second=.5, early_second=r)
            m = cr.bc.Custody(**case)

            def rule(x):
                controls = np.tile(m.positive_anchor, (len(x), 1))
                controls[:, 2] *= np.exp(2*x[:, 1])
                controls[:, 4] *= np.exp(.5*x[:, 0])
                controls[:, 9] *= np.exp(x[:, 2])
                controls[:, 18] += x[:, 0]
                return m.recover(x, controls, np.zeros((len(x), 3)))

            x = m.center[None].copy()
            x[:, 5] *= .95
            x[:, 19] *= 1.05
            x[:, 1] = -.006
            result = cr.identity(m, case, rule, x, 1.)
            for key in ("stock", "cash", "transit", "eliminated", "direct"):
                self.assertLess(result[key], 1e-11)
            self.assertGreater(result["order_residual"], 1e-8)
            self.assertEqual(result["missed_storage"] > 0, r > 0)
            z = rule(x)
            z["client"] += .01
            self.assertGreater(cr.ledger(m, case, x, z)[0], .009)

    def test_signs_shared_by_ratio(self):
        n, d = np.array([.3, .2, -.3]), np.array([.2, .1, .2])
        signs = np.array(list(itertools.product([-1, 1], repeat=3)))
        values = (2+signs@n)/(4+signs@d)
        np.testing.assert_allclose(cr.ratio_range(2., n, 4., d), [min(values), max(values)])
        with self.assertRaises(ValueError):
            cr.ratio_range(2., n, .49, d)

    def test_overlapping_adjacent_signs(self):
        c = np.array([[.3], [.2], [.1]])
        s = np.array(list(itertools.product([-1, 1], repeat=4)))
        v = (1+s[:, :3]@c)/(1+s[:, 1:]@c)
        np.testing.assert_allclose(cr.growth(1., c), [v.min(), v.max()])
        self.assertLess(v.max(), (1+abs(c).sum())/(1-abs(c).sum()))

    def test_analytic_counterexample_and_duality(self):
        # Without any advance, S=I. Active urgency implies
        # I[t]+3a I[t-1] <= Q[t], impossible here for I[t]=I[t-1]=.5.
        case = next(cr.bc.designs())
        sol = dict(case=case, interior=True,
                   support=dict(lower={"q": 1.}, upper={"free": .20, "order": .5}))
        panel = ("m", ["a", "b"], np.ones(2), np.zeros(2), np.ones(2)*.5)
        for method, active, target in [
            ("coverage", True, 1-2/(1+3*.99)), ("free", False, .5),
            ("bounded", True, .6), ("uncapped", False, .6),
        ]:
            v, err, _ = cr.opt(sol, panel, "all", method, active)
            self.assertAlmostEqual(v, target, places=10)
            self.assertLess(err, 1e-9)
        proof = cr.strict_supply(case, panel, "all")
        self.assertGreater(proof["interior"], 0.)
        self.assertEqual(proof["slack_rush_months"], 1)

    def test_no_invented_adjacency_and_fixed_mix(self):
        first = dict(up=1.1, reverse=1.25, stock=[.8, 1.1], output=[1., 1.])
        second = dict(up=1.25, reverse=1.2, stock=[1., 1.], output=[.8, 1.2])
        policy = [dict(id=2, spans={"all": [.1, 2.]}, changes=dict(all=first, seller=second))]
        up, back = cr.pool_bounds(policy)
        self.assertAlmostEqual(up, 1.1/.8)
        self.assertAlmostEqual(back, 1.2/.8)
        data = np.array([1., 4., .2, .26])
        row = cr.pressure(data, data, [True, False, True, True], policy, "all")
        self.assertEqual(row["pairs"], 1)
        self.assertEqual(row["excessive_moves"], 1)
        self.assertEqual(row["pool_excess"], 0)
        self.assertAlmostEqual(row["observed_up"], 1.3)
        self.assertAlmostEqual(row["ratio_error"], (1.3-1.1)/(1.3+1.1))

    def test_portable_and_tamper(self):
        record = cr.validate(cr.read(cr.OUT))
        record["checks"][0]["bounded"]["active"] += .02
        with self.assertRaises(ValueError):
            cr.validate(record)


if __name__ == "__main__":
    unittest.main()
