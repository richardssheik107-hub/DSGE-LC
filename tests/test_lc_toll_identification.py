"""Tests for the pricing, physical-domain and rank restrictions in batch.py."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import toll_identification as toll
from scripts.lc_evidence.record import read


class TestTollIdentification(unittest.TestCase):
    def test_market_equivalence_does_not_imply_equal_invoices(self):
        # Individual marginal derivatives hold the service price fixed.
        q, L, cbar, p, m = .217, .079, .4, .55, .22
        cash = []
        for tau, xi in ((.6, 2.5), (.75, 1.6)):
            t = tau*L
            theta = tau*cbar
            fee = p-m/2 + xi*(t-theta*q)

            def profit(output, processing):
                goods = p*(output-processing)+processing*fee
                return goods-m*output+m*processing/2-xi*(processing-theta*output)**2/2

            h = 1e-6
            dq = (profit(q+h, t)-profit(q-h, t))/(2*h)
            dt = (profit(q, t+h)-profit(q, t-h))/(2*h)
            self.assertAlmostEqual(dt, 0., 9)
            self.assertAlmostEqual(dq, p-m+theta*xi*(t-theta*q), 9)
            cash.append([profit(q, t), dq, p*(L-t)+(fee+m/2)*t, t, fee])
        np.testing.assert_allclose(cash[0][:3], cash[1][:3], rtol=0., atol=1e-10)
        self.assertNotAlmostEqual(cash[0][3], cash[1][3])
        self.assertNotAlmostEqual(cash[0][4], cash[1][4])

    def test_affine_bound_vs_all_three_month_sequences(self):
        m, h, _ = toll.grid.b.solve(toll.grid.PLAN["chosen"])
        summary, margins = toll.physical(m, h)
        # Shorten the horizon only for this independent exhaustive unit check.
        signs = np.array(list(itertools.product(range(16), repeat=3)))
        dx = np.zeros((len(signs), m.ns))
        for col in signs.T:
            dx = dx@h["solution"]["transition"].T
            dx[:, :4] += m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        dy = dx@h["solution"]["policy"].T
        x = m.center+dx*m.scale
        level = m.positive_anchor*(1+dy)
        q = level[:, 0]
        v = q+m.p.inventory_survival*x[:, 18]-level[:, 17]
        for key, actual in [("output", q), ("due", x[:, 19]),
                            ("delivery_at_one", (1-m.share)*v-x[:, 19]),
                            ("own_at_one", q-x[:, 19])]:
            self.assertAlmostEqual(min(actual), toll.lower(margins[key][:13]), 12)
            self.assertLessEqual(summary["minimum"][key], min(actual)+1e-12)

    def test_boundary_has_an_adverse_branch(self):
        price = np.array([3., .1, -.2])
        term = np.array([0., -.35, .41])
        ratios = []
        for x, y in itertools.product([-1, 1], repeat=2):
            w = np.array([1., x, y])
            ratios.append(-(term@w)/(price@w))
        lo, hi = toll.boundary(price, term)
        self.assertLessEqual(lo, max(ratios))
        self.assertGreaterEqual(hi, max(ratios))
        with self.assertRaises(ValueError):
            toll.boundary(price, 10*term)

    def test_42_records_and_identification(self):
        rec = toll.validate(read(toll.OUT))
        self.assertEqual(42-len(rec["duplicates"]), 24)
        self.assertEqual(len(rec["pairs"]), 10)
        for x in rec["rank"]:
            self.assertLess(x["market"][1], x["market"][0]*1e-6)
            self.assertGreater(x["with_receipts"][1], 1e-3)
        rec["rank"][0]["jacobian"][0][0] += .1
        with self.assertRaises(ValueError):
            toll.validate(rec)

    def test_slack_and_raw_misses_are_separate(self):
        rec = toll.validate(read(toll.OUT))
        misses = sum(pair[name]["failed"] for name in ("first", "second") for pair in rec["pairs"])
        self.assertGreater(misses, 0)
        rec["pairs"][0]["first"]["minimum"]["delivery_at_one"] = -.01
        with self.assertRaises(ValueError):
            toll.validate(rec)


if __name__ == "__main__":
    unittest.main()
