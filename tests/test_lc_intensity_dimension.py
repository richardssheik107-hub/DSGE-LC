"""Portable checks for the projected yearly and monthly utilization restrictions."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import intensity_dimension as d


class TestIntensityDimension(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(3), 5)
        self.m = np.tile(np.arange(5), 3)
        self.q = np.random.default_rng(99).uniform(30, 70, (15, 3))

    def test_one_set_of_intercepts_and_common_scale(self):
        zero = np.zeros_like(self.y)
        for y, m, group in [(self.y, zero, self.y), (zero, self.m, self.m), (zero, zero, zero)]:
            expected = d.rd.factor(self.q, group, .5)
            self.assertAlmostEqual(d.additive(self.q, y, m, .5), expected, 8)
        scaled = self.q * np.linspace(.7, 1.1, len(self.q))[:, None]
        self.assertAlmostEqual(d.additive(self.q, self.y, self.m, 0.),
                               d.additive(scaled, self.y, self.m, 0.), 8)

    def test_additive_effects_and_interactions(self):
        u = np.log(40.) + np.sin(np.arange(15))[:, None] * [.15, -.25, .05]
        u += self.y[:, None] * [.07, .01, -.08]
        u[:, 2] += .15 * np.cos(self.m)
        q = np.exp(u)
        joint = d.additive(q, self.y, self.m, 0.)
        self.assertAlmostEqual(joint, 0., 8)
        for group in [self.y, self.m]:
            self.assertGreater(d.rd.factor(q, group), .005)
        q[6, 2] *= 1.4
        self.assertGreater(d.additive(q, self.y, self.m, .5), .005)
        self.assertAlmostEqual(d.additive(q, self.y, np.arange(15), 0.), 0., 8)

    def test_invalid_rates_and_rounding(self):
        for bad in [.5, 101., np.nan]:
            self.q[0, 0] = bad
            with self.assertRaises(ValueError):
                d.additive(self.q, self.y, self.m, .5)
        self.q[0, 0] = 100.
        self.assertLessEqual(d.additive(self.q, self.y, self.m, .5),
                             d.additive(self.q, self.y, self.m, 0.) + 1e-8)

    def test_portable_results_and_tamper(self):
        v = d.validate(d.read(d.OUT))
        row = v['result']['extended']
        self.assertEqual(row['upper_relaxed'], 0)
        self.assertAlmostEqual(row['both'], .1061334262, 8)
        self.assertGreater(row['leave']['year']['both'], .039)
        for k, val in [('both', 1.), ('n', 34)]:
            copy = deepcopy(v)
            copy['result']['extended'][k] = val
            with self.assertRaises(ValueError):
                d.validate(copy)


if __name__ == '__main__':
    unittest.main()
