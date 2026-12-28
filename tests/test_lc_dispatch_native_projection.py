from itertools import product
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_native_projection as projection


class NativeProjectionTests(TestCase):
    def assert_witness(self, data, result):
        lo, hi, t, u, r, c, w, floor = data
        q, x = result
        self.assertEqual(q.shape, (3,))
        self.assertEqual(x.shape, (3,))
        self.assertTrue((q >= lo).all() and (q <= hi).all())
        self.assertTrue((q >= t+x).all() and (q <= t+x+np.minimum(u, r)).all())
        self.assertTrue((x >= 0.).all() and (x <= w).all())
        self.assertLessEqual(x.sum(), c)
        self.assertGreaterEqual(q.sum(), floor)

    def test_floor_and_shared_cap_at_exact_boundary(self):
        data = ([4, 2, 1], [5, 4, 2], [1, 1, 1], [10, 1, 3], [1, 2, 4], 5, [4, 2, 8], 11)
        result = projection.project(*data)
        np.testing.assert_array_equal(result[0], [5, 4, 2])
        np.testing.assert_array_equal(result[1], [3, 2, 0])
        self.assert_witness(data, result)
        self.assertIsNone(projection.project(*data[:5], 4, *data[6:]))
        self.assertIsNone(projection.project(*data[:-1], 12))

    def test_zero_conversion_and_no_reassignment_of_fixed_toll(self):
        data = ([1, 2, 1], [5, 4, 3], [1, 1, 1], [4, 3, 2], [3, 2, 2], 0, [8, 8, 8], 10)
        result = projection.project(*data)
        np.testing.assert_array_equal(result[1], [0, 0, 0])
        self.assert_witness(data, result)
        self.assertIsNone(projection.project(*data[:2], [6, 1, 1], *data[3:]))

    def test_a_line_cannot_convert_its_neighbour_contract(self):
        data = ([4, 1, 1], [5, 4, 4], [1, 1, 1], [2, 4, 4], [1, 4, 4], 20, [1, 9, 9], 6)
        self.assertIsNone(projection.project(*data))

    def test_exact_binary_fractional_witness(self):
        data = ([.5, .5, .5], [.75, .625, .5], [.25, .25, .25], [.25, .25, .25],
                [.125, .25, .25], .375, [.5, .5, .5], 1.6875)
        result = projection.project(*data)
        self.assert_witness(data, result)
        self.assertEqual(result[1].sum(), .3125)

    def test_enumerates_small_integer_contracts(self):
        rng = np.random.default_rng(707)
        for i in range(100):
            lo = rng.integers(1, 5, 3)
            hi = lo+rng.integers(0, 5, 3)
            t, u, r, w = rng.integers(1, 5, (4, 3))
            c, floor = rng.integers(0, 13, 2)
            data = (lo, hi, t, u, r, c, w, floor)
            known = []
            for row in product(*(range(int(cap)+1) for cap in w)):
                x = np.array(row)
                q = np.minimum(hi, t+x+np.minimum(u, r))
                if (q >= np.maximum(lo, t+x)).all() and x.sum() <= c and q.sum() >= floor:
                    known.append(x.sum())
            with self.subTest(case=i):
                result = projection.project(*data)
                if known:
                    self.assertIsNotNone(result)
                    self.assert_witness(data, result)
                    self.assertEqual(result[1].sum(), min(known))
                else:
                    self.assertIsNone(result)

    def test_invalid_quantities_and_empty_interval(self):
        data = [[1, 1, 1], [3, 3, 3], [1, 1, 1], [3, 3, 3], [3, 3, 3], 2, [1, 1, 1], 4]
        self.assertIsNone(projection.project([4, 1, 1], *data[1:]))
        for i, bad in [(0, [1, 1]), (2, [1, 1, np.inf]), (4, [1, -1, 1]),
                       (5, [1]), (6, [1., 1., 1.+0j]), (7, -1)]:
            with self.subTest(field=i), self.assertRaises(ValueError):
                case = data.copy()
                case[i] = bad
                projection.project(*case)
