"""Synthetic cross-checks for the first-date common-kernel condition."""
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence.dispatch_industry_common_kernel import feasible


def _lp_extremes(f, p, lower, upper, t, x):
    """Independent LP: weights, weighted second quotes, and the first mark."""
    w = np.eye(17)[:8]
    payment = np.eye(17)[8:16]
    h = np.eye(17)[16]
    lo, hi = lower.copy(), upper.copy()
    lo[t] = hi[t] = x
    rows = np.vstack((p@w, -p@w, h-payment.sum(0), payment.sum(0)-h,
                      lo[:, None]*w-payment, payment-hi[:, None]*w))
    rhs = np.r_[f+1.e-8, -f+1.e-8, 1.e-8, 1.e-8, np.zeros(16)]
    result = []
    for objective in (h, -h):
        out = linprog(objective, A_ub=rows, b_ub=rhs, A_eq=[w.sum(0)], b_eq=[1.],
                      method='highs', options={'primal_feasibility_tolerance': 1.e-10})
        if out.status == 2:
            return None
        if not out.success:
            raise AssertionError(out.message)
        result.append(out.x[-1])
    return result


class CommonKernelTests(unittest.TestCase):
    def setUp(self):
        self.one = np.ones(8)

    def test_interior_x_only(self):
        # F1 forces half the mass onto child 0. H1=(x+1)/2, so a gross
        # ratio 4/3 requires x=2 up to the two pricing tolerances.
        p = np.full(8, 2.)
        p[0] = 1.
        upper = self.one.copy()
        upper[0] = 3.
        def check(l, h):
            return feasible(1.5, p, self.one, upper, 0, l, h, 4/3, 4/3)
        self.assertTrue(check(.1, 5.))
        self.assertTrue(check(2., 2.))
        self.assertFalse(check(1., 1.))
        self.assertFalse(check(3., 3.))
        self.assertFalse(check(1., 1.9))
        self.assertFalse(check(3.1, 5.))

    def test_separate_marks_need_not_be_joint(self):
        p = np.repeat([1., 2.], 4)
        q = 2*p
        # Each mark in isolation is attainable. H1=2 requires the
        # first group alone, which would price the near contract at 1.
        self.assertFalse(feasible(1.5, p, q, q, 0, 2., 2., .99, 1.01))
        self.assertTrue(feasible(1.5, p, q, q, 0, 2., 2., .66, .67))
        self.assertTrue(feasible(1., p, q, q, 0, 2., 2., 1., 1.))

    def test_first_and_far_errors_once_each(self):
        one = self.one
        def test(f, r):
            return feasible(f, one, one, one, 2, 1., 1., r, r)
        self.assertTrue(test(1.+1.e-8, 1.))
        self.assertFalse(test(np.nextafter(1.+1.e-8, np.inf), 1.))
        self.assertTrue(test(1., 1.+1.e-8))
        self.assertFalse(test(1., 1.+1.1e-8))
        self.assertTrue(test(1., 1.-.9e-8))
        self.assertFalse(test(1., 1.-1.1e-8))
        # Child bounds receive no new additive tolerance.
        self.assertFalse(feasible(1., one, one, one, 1, 1.+1.e-12, 2., .5, 2.))

    def test_intersection_with_lp(self):
        gen = np.random.default_rng(878)
        for j in range(24):
            p = gen.uniform(.3, 1.7, 8)
            f = gen.uniform(p.min(), p.max())
            q = gen.uniform(.5, 1.3, 8)
            upper = q+gen.uniform(.04, .25, 8)
            t = j % 8
            l, h = q[t]+.005, upper[t]-.003
            cases = [(l, _lp_extremes(f, p, q, upper, t, l)),
                     (h, _lp_extremes(f, p, q, upper, t, h))]
            low = min(x/z[1] for x, z in cases)
            high = max(x/z[0] for x, z in cases)
            for a, b, want in [(low-.03, low-1.e-6, False), (low-.01, low+1.e-6, True),
                               (high-1.e-6, high+.01, True), (high+1.e-6, high+.03, False)]:
                with self.subTest(child=t, lo=a, hi=b):
                    self.assertIs(feasible(f, p, q, upper, t, l, h, a, b), want)
                    ix = gen.permutation(8)
                    u = np.flatnonzero(ix == t)[0]
                    self.assertIs(feasible(f, p[ix], q[ix], upper[ix], u, l, h, a, b), want)

    def test_empty_and_invalid_inputs(self):
        one = self.one
        self.assertFalse(feasible(3., one, one, one, 0, .5, 1., .9, 1.1))
        self.assertFalse(feasible(1., one, one, one, 0, 1.1, .9, .9, 1.1))
        self.assertFalse(feasible(1., one, one, one, 0, 1., 1., 1.2, 1.))
        for args in [(1., one, one, one, True), (1., one, one, one, 8),
                     (0., one, one, one, 1), (np.nan, one, one, one, 1),
                     (1., one[:-1], one, one, 1), (1., one, -one, one, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                feasible(*args, 1., 1., .9, 1.1)
