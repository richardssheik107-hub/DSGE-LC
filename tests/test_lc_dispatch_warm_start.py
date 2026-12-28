import unittest
from collections import Counter

import numpy as np

from scripts.lc_evidence import dispatch_warm_start as warm


def leaf(gaps, scales=None):
    x, v = np.zeros((len(gaps), 27)), np.zeros((len(gaps), 32))
    x[:, 1] = 1. if scales is None else scales
    x[:, 26] = np.arange(len(gaps))
    v[:, 0] = gaps
    return x, v


class LinearLeaf:
    ns, nu = 27, 32

    def __init__(self, overshoot=False):
        self.overshoot = overshoot
        self.calls = Counter()

    def residual(self, a, b, scaled=True):
        r = b.copy()
        r[:, 0] -= a[:, 0]
        return r if scaled else r*a[:, 1, None]

    def block(self, a, b, child):
        if child is not None:
            raise AssertionError('The warm start may only evaluate terminal blocks')
        ids = a[:, 26].astype(int)
        self.calls.update(ids.tolist())
        step = -self.residual(a, b)
        if self.overshoot:
            # Force one full-step rejection when both the worst residual and
            # any sum-based merit rise. The half-step settles just row 2.
            step[(ids == 1) & (b[:, 0] > .8)] *= 3.
            step[(ids == 2) & (b[:, 0] > .2)] *= 2.
        return step, np.zeros((len(a), self.nu, self.ns))


class WarmStartTests(unittest.TestCase):
    def test_already_settled_leaf_uses_no_newton_block(self):
        x, v = leaf([0., 1.e-10, -5.e-11])
        t = LinearLeaf()
        new_v, receipt = warm.initialize(t, x, v)
        np.testing.assert_array_equal(new_v, v)
        self.assertEqual(t.calls, {})
        self.assertTrue(receipt['converged'])
        self.assertEqual(receipt['steps'], [])
        self.assertEqual(receipt['active'], [0])
        self.assertEqual(receipt['initial'], 1.e-10)
        self.assertEqual(receipt['limit'], 1.e-10)

    def test_activity_checks_both_raw_and_scaled_rows_without_resetting_others(self):
        x, v = leaf([5.e-11, 5.e-11, 2.e-10], [1., 10., .1])
        x0, v0 = x.copy(), v.copy()
        t = LinearLeaf()
        new_v, receipt = warm.initialize(t, x, v)
        # Row 1 fails only raw and row 2 only scaled. Row 0 is already settled.
        self.assertEqual(t.calls, {1: 1, 2: 1})
        self.assertEqual(receipt['steps'], [1.])
        self.assertEqual(receipt['active'], [2, 0])
        self.assertTrue(receipt['converged'])
        self.assertAlmostEqual(receipt['initial'], 5.e-10, delta=1.e-24)
        self.assertEqual(receipt['limit'], 5.e-11)
        np.testing.assert_array_equal(new_v[:, 0], [5.e-11, 0., 0.])
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(v, v0)

    def test_common_backtracking_and_activity_after_accepted_steps(self):
        x, v = leaf([.25, 1., .25])
        t = LinearLeaf(overshoot=True)
        new_v, receipt = warm.initialize(t, x, v)
        self.assertEqual(receipt['initial'], 1.)
        self.assertEqual(receipt['steps'], [.5, 1.])
        self.assertEqual(receipt['active'], [3, 2, 0])
        self.assertEqual(t.calls, {0: 2, 1: 2, 2: 1})
        self.assertTrue(receipt['converged'])
        self.assertEqual(receipt['limit'], 0.)
        np.testing.assert_array_equal(new_v, np.zeros_like(v))
        np.testing.assert_array_equal(v[:, 0], [.25, 1., .25])
