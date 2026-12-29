import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_use as use


class ConditionalUse(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[100., 50., 50., 0., 0.]]*3)
        self.h = np.zeros_like(self.x)

    def test_trade_once(self):
        self.x[1, 3:] = [4., 8.]
        lo, hi, q, Q = use.segments(self.x, self.h)
        np.testing.assert_allclose(lo, [91., 99., 91.*.99+99.])
        np.testing.assert_allclose(hi, [103., 99., 103.*.99+99.])
        self.assertEqual((q, Q), (100., 100.))

    def test_middle_level_cannot_be_used_twice(self):
        self.h[1, 1] = 10.
        z = use.intervals([[.99, .99], [1.05, 1.05]], use.segments(self.x, self.h))
        self.assertTrue((z['low'] < 0.).all() and (z['high'] > 0.).all())
        np.testing.assert_array_equal(z['orig'], [True, False])
        np.testing.assert_allclose(z['radius'], [0., 6.], atol=1.e-12)
        self.assertFalse(z['plus'][1])

    def test_no_switching_the_anchor_midway(self):
        self.h[0, 0] = 10.
        self.x[1, 0] -= 8.
        self.x[2, 0] += 8.
        z = use.intervals([[1., 1.]], use.segments(self.x, self.h))
        self.assertTrue(z['minus'][0] and z['plus'][0])
        self.assertAlmostEqual(z['radius'][0], 8.)
        self.assertEqual(use.classify(z, np.array([True]))['linking'], 1)

    def test_separate_dates_and_hold_floor(self):
        z = use.intervals([[.99, .8], [1.2, .99], [.99, .99]], use.segments(self.x, self.h))
        rec = use.classify(z, np.array([True, True, False]))
        self.assertEqual((rec['count'], rec['covered'], rec['uncovered']), (1, 0, 1))
        self.assertEqual(rec['forced_down_paths'], 1)
        np.testing.assert_allclose(z['radius'], [19., 21., 0.], atol=1.e-12)

    def test_units_on_one_tree(self):
        f = np.ones(512)
        old, _ = use.anchors(f, f, 101., 1., 99., 100., 90.)
        new, gap = use.anchors(f, f, 90., 0., 99., 100., 90.)
        self.assertTrue(old.all() and not new.any())
        self.assertAlmostEqual(gap, .1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            use.intervals([[0., 1.]], use.segments(self.x, self.h))
        self.h[0, 2] = 55.
        with self.assertRaises(ValueError):
            use.segments(self.x, self.h)
        with self.assertRaises(ValueError):
            use.anchors(np.ones(4096), np.ones(4096), 1., 0., 1., 1., 1.)


if __name__ == '__main__':
    unittest.main()
