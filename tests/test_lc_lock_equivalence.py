"""Portable checks. The R7 coefficient archive is only used by the replay command."""
import unittest

import numpy as np

from scripts.lc_evidence import lock_equivalence as lock
from scripts.lc_evidence.record import read


class TestLockEquivalence(unittest.TestCase):
    def test_positions_and_delivery_receipts(self):
        h = np.array([[-2., 1., 1.], [-2., 1., 1.]])
        lots = np.array([.25, .8])
        payoff = np.array([.9, -.6])
        a = lock.shift(h, lots)
        np.testing.assert_allclose(lock.shift(a, -lots), h)
        np.testing.assert_allclose(a.sum(axis=1), 0., atol=1e-15)
        np.testing.assert_allclose((a[:, 0]-h[:, 0])*payoff, lots*payoff)
        np.testing.assert_allclose((a[:, 1]-h[:, 1])*payoff, -lots*payoff)
        np.testing.assert_allclose(a[:, 2], h[:, 2])

    def test_purchase_gradient_and_wrong_strike(self):
        probability_sdf = np.array([.36, .58])
        later = np.array([.82, 1.37])
        fair = probability_sdf@later/probability_sdf.sum()
        order, prev, next_c, k = .22, .15, np.array([.2, .25]), .7

        def utility(c, a, strike):
            bill = c*((1-a)*later+a*strike)
            net = np.array([.38, .48])*c**.3-bill-k/2*(next_c-c)**2
            return -k/2*(c-prev)**2+probability_sdf@net

        def gradient(a, strike):
            h = 1e-6
            return (utility(order+h, a, strike)-utility(order-h, a, strike))/(2*h)

        for a in [.5, 1.]:
            self.assertAlmostEqual(gradient(a, fair), gradient(0, fair), 9)
            self.assertAlmostEqual(gradient(a, fair+.1)-gradient(0, fair),
                                   -.1*a*probability_sdf.sum(), 9)

    def test_actual_positions_and_wealth_in_the_local_model(self):
        op = lock.risk.au.op
        m, sol, _ = op.solve(list(op.designs())[10])
        x = np.tile(m.moving_center(sol["coefficients"]), (2, 1))
        x[:, :4] += m.eps[[0, 15]]*.01

        def policy(states):
            a = m.controls(sol["coefficients"], states)
            a["settlement_error"] = np.zeros(len(states))
            return a

        base = policy(x)
        for fraction in (.5, 1.):
            states = x.copy()
            states[:, m.hslice] = lock.shift(states[:, m.hslice], fraction*x[:, 5])
            z = lock.locked(m, policy, states, fraction)
            gap = lock.compare(m, (x, base), (states, z), fraction)
            self.assertLess(max(gap.values()), 1e-12)
            y = m.successors(states, z).reshape(-1, m.ns)
            g = lock.locked(m, policy, y, fraction)
            tests = lock.check(m, states, z, y, g, fraction)
            for test in tests:
                r = test["raw"]
                self.assertLess(max(abs(r[k]) for k in
                                    ("E33.budget_I", "E33.budget_D", "identity")), 1e-12)
        with self.assertRaises(ValueError):
            lock.locked(m, policy, x, 1.01)

    def test_replication_necessary_condition(self):
        q = np.array([.96, .97, .95, .97])
        payoff = np.array([.2, -.1, .2, -.2])
        F = .5+(.1*payoff+.05)/q
        self.assertLess(lock.span(q, payoff, F)["rms"], 1e-13)
        F[0] += .01
        self.assertGreater(lock.span(q, payoff, F)["rms"], 1e-4)
        with self.assertRaises(ValueError):
            lock.span(q, q, F)

    def test_frozen_record_and_certificate(self):
        v = lock.validate(read(lock.OUT))
        self.assertEqual(sum(s["nodes"] for s in v["results"]), 1656)
        self.assertGreater(v["two_month"]["rms"], 1e-4)
        self.assertLess(v["two_month"]["spread"], -1e-6)
        np.testing.assert_allclose(v["two_month"]["direct"], v["two_month"]["recursive"],
                                   rtol=0., atol=1e-11)
        v["two_month"]["gram"][3][3] *= .1
        with self.assertRaises(ValueError):
            lock.validate(v)
        v = read(lock.OUT)
        v["results"][1]["means"]["D"] += .0001
        with self.assertRaises(ValueError):
            lock.validate(v)


if __name__ == "__main__":
    unittest.main()
