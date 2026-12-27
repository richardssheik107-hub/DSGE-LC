import unittest
from fractions import Fraction as F

from scripts.lc_evidence import dispatch_transfer as exact
from scripts.lc_evidence import dispatch_transfer_check as lp
from tests.lc_live_highs import setUpModule  # Reset the process-wide scheduler for this module.


class TransferLpTests(unittest.TestCase):
    def assert_bound(self, rows, *, free, expected):
        ratio, gap, stock, sales, tolerance = (tuple(map(float, column)) for column in zip(*rows, strict=True))
        self.assertEqual(len(set(tolerance)), 1)
        bounds = exact.bands(rows, free)
        self.assertEqual(exact.lower_bound(bounds), expected)
        self.assertAlmostEqual(lp.solve(ratio, gap, stock, sales, tolerance[0], free),
                               float(expected), delta=1.e-10)

    def test_free_opening_drops_first_equation_but_retains_its_stock_limit(self):
        rows = [(1, -3, 1, 1, 0), (1, 2, 0, 1, 0)]
        # The first close can be as low as -1. That requires a change of -2
        # in the first month and leaves +1 in the second. With only the
        # second equation the first close still cannot absorb both units.
        self.assert_bound(rows, free=False, expected=F(2))
        self.assert_bound(rows, free=True, expected=F(1))

    def test_units_follow_observed_production_at_every_transition(self):
        rows = [(2, 1, 1, 1, 0), (F(1, 2), F(1, 2), F(1, 4), F(1, 2), 0), (3, -1, 0, 1, 0)]
        # With all amounts in the first month's units, the gaps are 1, 1, -1.
        # The first two must sum to at least 3/2 after the second close, so
        # equal changes of 3/4 are optimal; closes 1/4 and 1/2 attain them.
        common = [(1, 1, 1, 1, 0), (1, 1, F(1, 2), 1, 0), (1, -1, 0, 1, 0)]
        tonnes = [(q, 1000*g, 1000*z, 1000*f, 1000*margin) for q, g, z, f, margin in rows]
        for case in (rows, common, tonnes):
            with self.subTest(case=case):
                self.assert_bound(case, free=False, expected=F(3, 4))
                self.assert_bound(case, free=True, expected=F(1, 2))

    def test_sales_reductions_alone_cannot_cover_a_negative_gap(self):
        rows = [(1, -1, 0, 2, F(1, 4)), (1, F(1, 2), 0, 1, F(1, 4))]
        # Zero carry means each change must absorb its own gap. The first
        # allows at most -3/4, so an increase of at least 3/8 of sales is
        # necessary even though the second month is feasible with a reduction.
        self.assert_bound(rows, free=False, expected=F(3, 8))
        bounds = exact.bands(rows, False)
        self.assertFalse(exact.feasible(bounds, 0, 10))
        self.assertTrue(exact.feasible(bounds, F(-3, 8), F(3, 8)))
        self.assert_bound(rows, free=True, expected=F(1, 4))
        self.assertTrue(exact.feasible(exact.bands(rows, True), 0, 1))
