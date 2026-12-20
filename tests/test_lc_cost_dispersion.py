"""Shock-date volatility diagnostics."""
from copy import deepcopy
import unittest
import numpy as np
from scripts.lc_evidence import cost_dispersion as d


class DispersionTests(unittest.TestCase):
    def test_common_multiplier(self):
        h = np.zeros((64,3,3))
        h[9] = -4*np.eye(3)
        h[39] = np.eye(3)
        v = d.limits(h)
        self.assertIsNone(v['all']['constant_dates'])
        for k in ['common','diagonal','matrix']:
            self.assertAlmostEqual(v['all'][k],4.)
            self.assertAlmostEqual(v['within'][k],4.)
            self.assertIsNone(v['earlier'][k])

    def test_correlation_direction(self):
        h = np.zeros((64,3,3))
        h[0] = -np.eye(3)
        h[1,0,1] = h[1,1,0] = .5
        v = d.limits(h)
        self.assertIsNone(v['all']['diagonal'])
        self.assertAlmostEqual(v['all']['matrix'],7.)
        b = np.tile(np.eye(3),(64,1,1))
        self.assertAlmostEqual(d.witness(h+.25*b,b,.25,'all','matrix',7.),.25)

    def test_missing_denominator(self):
        with self.assertRaises(ValueError):
            d.limits(np.zeros((64,3,3)))

    def test_dates(self):
        x = np.random.default_rng(23).normal(size=(4,27,64,3))
        a,b = d.grams(x)
        h = d.cf.forms(x)
        np.testing.assert_allclose(a.sum(0),h[2]-.12*h[0]-.18*h[1]+.175*h[4],atol=1e-10)
        np.testing.assert_allclose(b.sum(0),h[5])

    def test_summary(self):
        v = d.validate(d.read(d.OUT))
        a = v['data'][0]['bounds']
        self.assertGreater(a['all']['matrix']['minimum'],25.)
        self.assertGreater(a['within']['matrix']['minimum'],700.)
        bad = deepcopy(v)
        bad['data'][0]['bounds']['all']['matrix']['minimum'] = 0.
        with self.assertRaises(ValueError):
            d.validate(bad)
