"""Synthetic batches, settlement timing and exact partial identification."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_pickup as case


def sample():
    # One common obligation and stock scale. X and M fill the respective
    # seller and buyer identities exactly at no additional deferrals.
    row = lambda y: np.full((1, 3), y, dtype=float)
    p = dict(held=row(.04), due=row(.4), batch=row(.401), Cprev=row(.4),
             reserve=row(.1), flex=row(.35))
    levels = np.array([[100, 50, 30, 0, 0], [100, 50, 30, 30, 40], [100, 50, 30, 30, 40]])
    return p, levels


class PickupTest(unittest.TestCase):
    def test_two_lots_and_one_loss(self):
        p, x = sample()
        h = case.matrix(p, x)
        weights = np.array([1., .1, .12])
        slack = h[0]@weights
        self.assertAlmostEqual(slack[7], 1.+.99*.5-.5-(.4-.04+.99*.04)-.35*.88)
        self.assertAlmostEqual(slack[13], 1.+.99*.5-.5-(.4-.04+.99*.04)-(.35*.88+.99*.042))
        self.assertAlmostEqual(slack[9], .003+.042)
        self.assertAlmostEqual(slack[15], .003+.042-.99*.042)
        self.assertAlmostEqual(slack[6], .5-.1-.04-.042)
        case.replay(p, x, [0], weights[None, :], False)
        other = case.matrix(p, x, inherited=True)[0]@weights
        self.assertAlmostEqual(slack[4]-other[4], .042)
        self.assertAlmostEqual(slack[7]-other[7], .99*.042)
        self.assertAlmostEqual(slack[9]-other[9], .99*.042)
        np.testing.assert_allclose(slack[11:], other[11:])
        case.replay(p, x, [0], weights[None, :], True)

    def test_cancellation_and_no_double_use(self):
        p, x = sample()
        z = case.matrix(p, x)[0]
        for i in (7, 13):
            self.assertEqual((z[i]-z[i+2])[2], 0.)
        self.assertAlmostEqual((z[6]+z[7])[2], 0.)
        self.assertAlmostEqual((z[6]+z[7])[1], 0.)
        x[1, 0] = 42
        x[0, 1] = 45
        h = case.matrix(p, x)
        self.assertTrue(np.isnan(case.project(h)).all())
        self.assertGreater(case.cut(p, x, np.zeros_like(x))[0], 0.)

    def test_geometry_including_boundary(self):
        p, x = sample()
        h = case.matrix(p, x)
        g = case.select(h, 'original')
        np.testing.assert_allclose(case.project(g)[0], [[case.OLD, 0.]]*2, atol=1.e-12)
        self.assertEqual(case.select(h, 'first').shape, (1, 11, 3))
        self.assertTrue(case.common_axis([[(0., .2), (.4, .5)], [(.5, .9)]]))
        self.assertFalse(case.common_axis([[(0., .2), (.4, .5)], [(.21, .39)]]))

    def test_same_pair_required_across_dates(self):
        p, x = sample()
        h = case.select(case.matrix(p, x), 'protection')
        a = np.array([[[-.12, 1., 0.]]])
        b = np.array([[[.1, -1., 0.]]])
        for layer in (a, b):
            self.assertTrue(np.isfinite(case.project(np.concatenate((h, layer), 1))).all())
        self.assertTrue(np.isnan(case.project(np.concatenate((h, a, b), 1))).all())

    def test_outer_never_tighter_at_same_point(self):
        p, x = sample()
        h = case.matrix(p, x)
        wide = case.matrix(p, x, np.full_like(x, .5, dtype=float))
        self.assertTrue((wide[:, :, 0] >= h[:, :, 0]).all())
        np.testing.assert_array_equal(wide[:, :, 1:], h[:, :, 1:])
        with self.assertRaises(ValueError):
            case.matrix(p, x[:2])
        with self.assertRaises(ValueError):
            case.matrix(p, x, -np.ones_like(x))

    def test_false_certificate_rejected(self):
        p, x = sample()
        h = case.matrix(p, x)
        doc = dict(low=.02, high=.020000001, best=0, point=[.1, .12])
        with self.assertRaisesRegex(ValueError, 'below certificate'):
            case.certificate(h, doc)


if __name__ == '__main__':
    unittest.main()
