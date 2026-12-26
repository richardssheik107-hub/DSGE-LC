import math
import unittest

import numpy as np

from scripts.lc_evidence import delivery_cost_pass as audit


class DeliveryCostPassTests(unittest.TestCase):
    def setUp(self):
        self.low = -math.log(11.)
        self.high = math.log(11.)
        self.edge = audit.Edge((0., 10.), (self.low, self.high), (-5., 5.), 0., 10., (1., 1.))

    def test_interior_observed_point_has_one_marginal_wedge(self):
        self.assertEqual(self.edge.interval((0., 0.)), (0., 0.))
        q = math.log(8. / 4.)
        lo, hi = self.edge.interval((q, q))
        self.assertAlmostEqual(lo, -2.)
        self.assertAlmostEqual(hi, -2.)
        self.assertIsNone(self.edge.interval((self.high + .1, self.high + .2)))

    def test_capacity_rents_produce_correct_half_lines(self):
        self.assertEqual(self.edge.interval((self.low, self.low)), (5., math.inf))
        self.assertEqual(self.edge.interval((self.high, self.high)), (-math.inf, -5.))
        self.assertEqual(self.edge.interval((self.low, self.high)), (-math.inf, math.inf))
        self.assertEqual(self.edge.interval((self.low, 0.)), (0., math.inf))

    def test_singleton_dispatch_allows_every_wedge(self):
        edge = audit.Edge((5., 5.), (0., 0.), (-1., -1.), 0., 10., (1., 1.))
        self.assertEqual(edge.interval((0., 0.)), (-math.inf, math.inf))
        self.assertIsNone(edge.interval((.01, .02)))

    def test_fraction_sets_keep_sign_zero_and_endpoint_membership(self):
        self.assertEqual(audit.fraction_range((-2., -1.), -4.), (.25, .5))
        self.assertIsNone(audit.fraction_range((-2., -1.), 4.))
        self.assertEqual(audit.fraction_range((0., 1.), 0.), (0., 1.))
        self.assertIsNone(audit.fraction_range((1., math.inf), 0.))
        self.assertEqual(audit.fraction_range((-math.inf, -4.), -4.), (1., 1.))

    def test_interval_union_preserves_gaps_and_touching_endpoints(self):
        united = audit.union([(.75, 1.), (0., .1), (.1, .25)])
        self.assertEqual(united, [(0., .25), (.75, 1.)])
        self.assertFalse(audit.admits(united, .5))
        self.assertEqual(audit.fixed_coverage([united, [(.3, .7)], [(.25, .25)]]), 2)
        self.assertEqual(audit.fixed_coverage([[(0., .25)], [(.25, .75)]]), 2)
        self.assertEqual(audit.fixed_coverage([[], []]), 0)

    def test_same_child_material_rate_and_linear_fraction(self):
        paths = [{kind: (1., 1.5) for kind in ('inner', 'nominal', 'outer')}]
        weights = np.array([.5, .5])
        result = audit.evaluate(paths, [self.edge], [2.], weights, (math.log(3.), 0.))
        self.assertAlmostEqual(result['expense_difference'][0], 2.)
        self.assertEqual(result['variable'], 'feasible')
        self.assertEqual(result['full'], 'excluded')
        self.assertAlmostEqual(result['nominal'][0][0], .5)
        reversed_result = audit.evaluate(paths, [self.edge], [2.], weights, (0., math.log(3.)))
        self.assertEqual(reversed_result['cause'], 'direction_or_zero')
        insufficient = audit.evaluate(paths, [self.edge], [.5], weights, (math.log(3.), 0.))
        self.assertEqual(insufficient['cause'], 'insufficient_amount')

    def test_near_tolerance_coverage_and_missingness_are_retained(self):
        inner_outer = [{kind: (None if kind == 'inner' else (0., 1.))
                        for kind in ('inner', 'nominal', 'outer')}]
        weights = np.array([.5, .5])
        ambiguous = audit.evaluate(inner_outer, [self.edge], [1.], weights, (0., 0.))
        self.assertEqual(ambiguous['full'], 'ambiguous')
        missing = audit.evaluate(inner_outer, [self.edge], [1.], weights, None)
        self.assertEqual(missing['full'], 'missing_cost')
        self.assertEqual(audit.fixed_coverage([missing['inner'], ambiguous['inner']]), 0)
        self.assertEqual(audit.fixed_coverage([missing['outer'], ambiguous['outer']]), 2)


if __name__ == '__main__':
    unittest.main()
