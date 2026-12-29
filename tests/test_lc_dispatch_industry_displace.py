import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_displace as d


class Displace(unittest.TestCase):
    def test_common_price_and_legs_are_distinct(self):
        actual = np.full(6, .03)
        model = np.tile(actual, (64, 1))
        model[0, [0, 4, 5]] -= .10
        model[1, [3, 4, 5]] -= .10
        model[2, [0, 3, 4, 5]] -= .10
        z = d.bounds(actual, model)
        for suffix in ('direction', 'band', 'close'):
            np.testing.assert_array_equal(z['prices_'+suffix][:4], [True, False, False, True])
            np.testing.assert_array_equal(z['legs_'+suffix][:4], [False, True, False, True])
            np.testing.assert_array_equal(z['raw_'+suffix][:4], [False, False, False, True])
            self.assertTrue(z['qi_'+suffix].all())

    def test_same_delta_is_required_for_sign_and_band(self):
        for name, j in [('prices', 0), ('legs', 3)]:
            a = np.full(6, .02)
            a[j] = .001
            m = np.tile(a, (64, 1))
            # Both legs force a negative shift past the sign threshold.
            m[0, 4:] += .015
            z = d.bounds(a, m)
            self.assertTrue(z[name+'_direction'][0])
            self.assertTrue(z[name+'_band'][0])
            self.assertFalse(z[name+'_close'][0])
            self.assertTrue(z[name+'_close'][1])

    def test_shape_and_inclusive_touch(self):
        a = np.zeros(6)
        m = np.zeros((64, 6))
        m[0, 4:] = [d.BAND, -d.BAND]
        m[1, 4:] = [np.nextafter(d.BAND, np.inf), -d.BAND]
        z = d.bounds(a, m)
        for case in ('raw', 'prices', 'legs'):
            self.assertTrue(z[case+'_direction'].all())  # leg signs are never scored
            self.assertTrue(z[case+'_close'][0])
            self.assertFalse(z[case+'_band'][1])  # common move alone would hide this miss

    def test_sign_boundaries_and_zero(self):
        ends = np.array([-d.EPS, 0., d.EPS])
        x = np.zeros(3)
        for target, expect in ((d.EPS, [True]*3), (-d.EPS, [True]*3),
                               (2*d.EPS, [False]*3), (-2*d.EPS, [False]*3)):
            np.testing.assert_array_equal(d._reaches_sign(x, target, ends, ends), expect)
        a = np.zeros(6)
        m = np.zeros((64, 6))
        m[0, 4:] = -.015
        m[1, 4:] = .015
        for key, values in d.bounds(a, m).items():
            if key in ('prices_close', 'legs_close'):
                self.assertFalse(values[:2].any())

    def test_physical_screen_and_delayed_layer(self):
        a = np.zeros(6)
        m = np.zeros((512, 6))
        m[0, 1] = 2*d.EPS
        m[1, 2] = .03
        z = d.bounds(a, m)
        self.assertEqual(len(z), 12)
        for key, v in z.items():
            self.assertEqual((v.shape, v.dtype), ((512,), np.dtype(bool)))
            self.assertEqual(v[0], key.endswith('_band'))
            self.assertFalse(v[1])
            self.assertTrue(v[2:].all())

    def test_half_range_and_unshifted_coordinates(self):
        rng = np.random.default_rng(155)
        a = rng.normal(0., .02, 6)
        m = a+rng.normal(0., .009, (512, 6))
        z = d.bounds(a, m)
        for key, moving, fixed in [('prices', [0, 4, 5], [1, 2, 3]), ('legs', [3, 4, 5], [0, 1, 2])]:
            err = m-a
            expected = ((np.ptp(err[:, moving], axis=1) <= 2*d.BAND)
                        & (abs(err[:, fixed]) <= d.BAND).all(1))
            np.testing.assert_array_equal(z[key+'_band'], expected)
            self.assertTrue(np.all(~z[key+'_close'] | (z[key+'_direction'] & expected)))
            self.assertTrue(np.all(~z['raw_close'] | z[key+'_close']))

    def test_reject_incomplete_or_nonfinite_address_set(self):
        a = np.zeros(6)
        for x in (np.zeros((63, 6)), np.zeros((64, 5)), np.zeros((8, 8, 6)),
                  np.full((64, 6), np.nan), np.zeros((64, 6), complex)):
            with self.assertRaises(ValueError):
                d.bounds(a, x)
        with self.assertRaises(ValueError):
            d.bounds(a[None], np.zeros((64, 6)))
