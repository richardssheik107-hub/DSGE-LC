import unittest

import numpy as np

from scripts.lc_evidence import dispatch_buffer_branch as audit


class BufferBranchTests(unittest.TestCase):
    def test_same_node_pricing_and_storage_cost(self):
        p = np.array([1., 2.])
        c = np.array([2., 3.])
        p_next = np.array([[1., 3.], [3., 3.]])
        c_next = np.array([[1., 4.], [3., 3.]])
        g, kernel = audit.evaluate(p, c, p_next, c_next, .9, 1., .99, .03)
        np.testing.assert_allclose(kernel, [[1.8, .45], [.9, .9]])
        expected = np.array([1.575, 2.7])
        np.testing.assert_allclose(g[:, 0], p+.03-.99*expected)
        np.testing.assert_allclose(g[:, 1], p-expected)
        self.assertTrue((g[:, 1] < g[:, 0]).all())

    def test_doubling_collateral_signs_preserves_expectation(self):
        p, c = np.array([.1]), np.array([2.])
        p8 = np.arange(1, 9, dtype=float)[None, :]
        c8 = p8+.5
        g8, m8 = audit.evaluate(p, c, p8, c8, .98, 2., .99, .005)
        g16, m16 = audit.evaluate(p, c, np.repeat(p8, 2, axis=1),
                                  np.repeat(c8, 2, axis=1), .98, 2., .99, .005)
        np.testing.assert_allclose(g16, g8, atol=1.e-14, rtol=0.)
        np.testing.assert_array_equal(m16, np.repeat(m8, 2, axis=1))

    def test_strict_cutoffs_and_multiple_nodes_in_one_tree(self):
        g = np.array([[[-2.e-8, -4.e-8], [-1.e-8, -2.e-8]],
                      [[1., -1.], [-1., -1.]]])
        scaled = g/4.
        include = np.array([[True, True], [True, False]])
        r = audit.statistics(g, scaled, include)
        self.assertEqual(r['n'], 3)
        self.assertEqual(r['main']['nodes'], [2, 1, 0])
        self.assertEqual(r['main']['trees'], [1, 1, 0])
        self.assertEqual(r['free']['nodes'], [3, 3, 1])
        self.assertEqual(r['free']['trees'], [2, 2, 1])
        self.assertEqual(r['free']['min_gradient'], -1.)

    def test_rejects_noninterior_consumption(self):
        with self.assertRaises(ValueError):
            audit.evaluate(np.array([1.]), np.array([0.]), np.array([[1.]]),
                           np.array([[1.]]), .99, 2., .99, .001)
