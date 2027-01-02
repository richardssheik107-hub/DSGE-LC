import unittest

import numpy as np

from scripts.lc_evidence.continuation_bridge import (
    admissible_faces,
    book_error,
    debt_intervals,
    local_rows,
)


class TestBridge(unittest.TestCase):
    def test_smooth_does_not_certify(self):
        face = (0, 1, -1)
        h = (0.0, 0.3, -0.3)
        for last in [-0.1, 0.1]:
            g = (0.0, 0.2, last)
            np.testing.assert_array_equal(local_rows(g, h, face, 0.3, 0.5, 1.0), 0.0)
            error, clearing = book_error(g, h, 0.3, 0.5, 1.0)
            self.assertEqual(clearing, 0.0)
            self.assertEqual(bool(np.max(abs(error)) > 0), last > 0)

    def test_interior_still_requires_capacity(self):
        h = (0.0, 0.4, -0.4)
        self.assertAlmostEqual(
            max(abs(book_error(np.zeros(3), h, 0.3, 1.0, 1.0)[0])), 0.1
        )
        self.assertNotIn((1, 1, -1), admissible_faces())

    def test_joint_price(self):
        _, _, d = debt_intervals(1.0, (0.99, 0.99), np.array([1.98, 2.0]), 2.0)
        self.assertEqual(d[0], 0)
        self.assertAlmostEqual(d[1], 0.01 - 2.5e-8, places=12)

    def test_no_negative_shadow(self):
        with self.assertRaises(ValueError):
            debt_intervals(1.0, (0.99, 0.99), 1.0, -1.0)
