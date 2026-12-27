import unittest

import numpy as np

from scripts.lc_evidence import dispatch_flex_support as fs


EPS = 1.e-10


def cut(lo, hi, flex, amount, mask):
    return fs.cut(np.array(lo, dtype=float), np.array(hi, dtype=float), np.array(flex, dtype=float),
                  float(amount), np.array(mask, dtype=bool))


class FlexSupportTests(unittest.TestCase):
    def assert_ok(self, result, expected):
        status, minimum = result
        self.assertEqual(status, 'ok')
        self.assertIsNotNone(minimum)
        self.assertGreaterEqual(minimum, 0.)
        self.assertLessEqual(minimum, 1.)
        self.assertAlmostEqual(minimum, expected, delta=2.e-15)

    def test_all_four_noncoverage_types_keep_the_same_eligible_branches(self):
        # The first branch cannot reach 1 even with a full cut, and the
        # second already exceeds 1. Their union leaves a true hole.
        lo, hi, flex = [0., 2.], [.5, 2.5], [.25, 1.]
        for mask, status in [([False, False], 'no_sign'), ([True, False], 'too_low'),
                             ([False, True], 'too_high'), ([True, True], 'disjoint')]:
            with self.subTest(mask=mask):
                self.assertEqual(cut(lo, hi, flex, 1., mask), (status, None))

    def test_minimum_uses_one_branch_with_both_feasible_endpoints(self):
        # The third branch has ample capacity but starts above the target.
        lo, hi, flex = [0., 0., 2.], [.2, .6, 3.], [1., 1., 10.]
        self.assert_ok(cut(lo, hi, flex, 1., [True, True, True]), .4-EPS)
        self.assert_ok(cut(lo, hi, flex, 1., [True, False, True]), .8-EPS)

    def test_no_cut_and_zero_flexible_shipments(self):
        self.assert_ok(cut([.25], [.75], [0.], .5, [True]), 0.)
        self.assertEqual(cut([.25], [.75], [0.], .875, [True]), ('too_low', None))
        self.assertEqual(cut([.25], [.75], [0.], .125, [True]), ('too_high', None))

    def test_absolute_tolerance_applies_to_both_endpoints_and_the_cut(self):
        self.assert_ok(cut([.25], [.75], [0.], .75+.5*EPS, [True]), 0.)
        self.assert_ok(cut([.75+.5*EPS], [1.], [0.], .75, [True]), 0.)
        self.assertEqual(cut([.25], [.75], [0.], .75+2.*EPS, [True]), ('too_low', None))
        self.assertEqual(cut([.75+2.*EPS], [1.], [0.], .75, [True]), ('too_high', None))
        self.assert_ok(cut([.125], [.25], [.75], 1., [True]), (.75-EPS)/.75)
        amount = 1.+.5*EPS
        self.assert_ok(cut([.125], [.25], [.75], amount, [True]), (amount-.25-EPS)/.75)
        self.assertEqual(cut([.125], [.25], [.75], 1.+2.*EPS, [True]), ('too_low', None))

    def test_invalid_inputs_raise_before_coverage_classification(self):
        lo, hi, flex, mask = np.array([.25]), np.array([.5]), np.array([.75]), np.array([True])
        cases = [
            (lo, hi, np.array([-.01]), .75, mask),
            (lo, hi, np.array([-.01]), .75, np.array([False])),
            (hi, lo, flex, .75, mask),
            (lo[:, None], hi, flex, .75, mask),
            (lo, hi, np.array([.75, .5]), .75, mask),
            (lo, hi, flex, .75, mask[:, None]),
            (lo, hi, flex, .75, np.array([1])),
            (lo, np.array([np.nan]), flex, .75, mask),
            (lo, hi, np.array([np.inf]), .75, mask),
            (lo, hi, flex, 0., mask),
            (lo, hi, flex, -.75, mask),
            (lo, hi, flex, np.inf, mask),
        ]
        for i, args in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                fs.cut(*args)
