from unittest import TestCase

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_overlap_cut as overlap
from tests.lc_live_highs import setUpModule


class OverlapCutTests(TestCase):
    def assert_witness(self, data, result):
        a, b, u, c, y, d, w, h = data
        f, x0, x1 = result
        self.assertIsInstance(f, float)
        self.assertTrue(0. <= f <= 1.)
        self.assertEqual(x0.shape, (2,))
        self.assertEqual(x1.shape, (8, 2))
        self.assertTrue(np.all(x0 >= 0.) and np.all(x1 >= 0.))
        self.assertTrue(np.all(x0 <= u+1e-12) and np.all(x1 <= w+1e-12))
        self.assertLessEqual(x0.sum(), c+1e-12)
        self.assertTrue(np.all(x1.sum(axis=1) <= h+1e-12))
        self.assertTrue(np.all(b+x0 >= f*a-1e-12))
        self.assertTrue(np.all(d+x0+x1 >= f*y-1e-12))
        np.testing.assert_allclose(x1, np.maximum(f*y-d-x0, 0.), rtol=0., atol=1e-12)

    def test_first_decision_covers_maxima_from_different_branches(self):
        y = np.zeros((8, 2))
        y[0, 0] = y[1, 1] = 4.
        data = (np.zeros(2), np.ones(2), np.array([3., 3.]), 2., y, np.ones((8, 2)),
                np.zeros((8, 2)), np.zeros(8))
        result = overlap.cut(*data)
        self.assertEqual(result[0], .5)
        np.testing.assert_array_equal(result[1], [1., 1.])
        self.assert_witness(data, result)

    def test_second_shared_contract_requires_a_common_first_conversion(self):
        data = (np.zeros(2), np.ones(2), np.array([0., 2.]), 1., np.full((8, 2), 4.),
                np.ones((8, 2)), np.full((8, 2), 5.), np.ones(8))
        result = overlap.cut(*data)
        self.assertEqual(result[0], .5)
        np.testing.assert_array_equal(result[1], [0., 1.])
        np.testing.assert_array_equal(result[2], np.tile([1., 0.], (8, 1)))
        self.assert_witness(data, result)

    def test_zero_first_contract_and_closed_full_loss(self):
        data = (np.array([1., 2.]), np.array([1., 2.]), np.full(2, 9.), 0.,
                np.full((8, 2), 2.), np.ones((8, 2)), np.ones((8, 2)), np.full(8, 2.))
        result = overlap.cut(*data)
        self.assertEqual(result[0], 1.)
        np.testing.assert_array_equal(result[1], [0., 0.])
        self.assert_witness(data, result)

    def test_independent_nodewise_lp(self):
        rng = np.random.default_rng(702)
        for i in range(20):
            a = rng.uniform(0., 5., 2)
            b = rng.uniform(.1, 4., 2)
            u = rng.uniform(0., 4., 2)
            c = rng.uniform(0., 5.)
            y = a+rng.uniform(0., 6., (8, 2))
            d = rng.uniform(.1, 5., (8, 2))
            w = rng.uniform(0., 4., (8, 2))
            h = rng.uniform(0., 5., 8)
            data = (a, b, u, c, y, d, w, h)
            with self.subTest(case=i):
                result = overlap.cut(*data)
                self.assert_witness(data, result)
                # Variables are the lost share and two conversion entries
                # at each of the nine observed decision nodes.
                constraints = np.zeros((27, 19))
                limits = np.empty(27)
                for node, (receipt, stock, shared) in enumerate(zip(np.vstack((a, y)),
                                                                     np.vstack((b, d)),
                                                                     np.r_[c, h])):
                    start = 1+2*node
                    for route in range(2):
                        row = 3*node+route
                        constraints[row, 0] = receipt[route]
                        constraints[row, 1+route] = -1.
                        constraints[row, start+route] = -1.
                        limits[row] = stock[route]
                    constraints[3*node+2, start:start+2] = 1.
                    limits[3*node+2] = shared
                lp = linprog(np.r_[-1., np.zeros(18)], A_ub=constraints, b_ub=limits,
                             bounds=[(0., 1.), *((0., v) for v in np.r_[u, w.ravel()])])
                self.assertTrue(lp.success, lp.message)
                self.assertAlmostEqual(result[0], -lp.fun, places=11)

    def test_rejects_invalid_stock_receipts_and_capacities(self):
        original = [np.ones(2), np.ones(2), np.ones(2), 1., np.ones((8, 2)),
                    np.ones((8, 2)), np.ones((8, 2)), np.ones(8)]
        replacements = [(1, [1., 0.]), (3, [1.]), (4, np.zeros((8, 2))),
                        (5, np.zeros((8, 2))), (6, np.ones((2, 8))),
                        (7, np.full(8, -1.)), (7, np.full(8, np.inf))]
        for i, invalid in replacements:
            with self.subTest(which=i), self.assertRaises(ValueError):
                data = original.copy()
                data[i] = invalid
                overlap.cut(*data)
