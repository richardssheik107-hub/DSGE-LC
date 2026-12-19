import unittest

import numpy as np

from scripts.lc_evidence import site_panel as s


class TestSitePanel(unittest.TestCase):
    def test_interval(self):
        self.assertEqual(s.support([[2, 5], [3, 9]], [10, 12], 0), (2, 4))
        lo, hi = s.support([[2, 5], [3, 9]], [10, 1], .5)
        self.assertGreater(lo, hi)
        with self.assertRaises(ValueError):
            s.support([[], [3, 9]], [10, 12], 0)

    def test_jensen_limit(self):
        rng = np.random.default_rng(1210)
        q = rng.normal(size=11)
        p = rng.uniform(90., 120., 12)
        cpi = rng.uniform(.9, 1.05, 12)
        v = rng.uniform(30., 60., (6, 12))
        u = s.pc.coefficients(q)
        for fraction in (0., .1, .6, 1.):
            low, _ = s.envelope(u, p, cpi, v, .2, .8, fraction, 8)
            for _ in range(40):
                fixed = rng.dirichlet(np.ones(len(v)))@v
                varying = rng.uniform(v.min(0), v.max(0))
                cost = rng.uniform(.2, .8)*((1-fraction)*fixed+fraction*varying)
                actual = np.cov(q, np.diff(np.log((p-cost)/cpi)))[0, 1]/np.var(q, ddof=1)
                self.assertGreaterEqual(actual+1.e-8, low)
        with self.assertRaises(ValueError):
            s.envelope(u, p, cpi, v, .2, 5., .1, 8)

    def test_lag_hull(self):
        rng = np.random.default_rng(202312)
        v = rng.uniform(8., 24., (4, 10))
        p = rng.uniform(5., 20., 10)
        cpi = rng.uniform(.95, 1.02, 10)
        g = rng.normal(size=6)
        checks = s.lag_envelope(g, p, cpi, v, .25, .86, (.55, v.mean(0)))
        lower = min(x['low'] for x in checks)
        upper = max(x['high'] for x in checks)
        for _ in range(80):
            charges = []
            for lag in range(4):
                idx = slice(3-lag, 10-lag)
                deflator = cpi[idx] if rng.random() > .5 else cpi[3:]
                rate = rng.uniform(.25, .86)
                charges.append(rate*(rng.dirichlet(np.ones(4))@v[:, idx])/deflator)
            value = p[3:]/cpi[3:] - rng.dirichlet(np.ones(4))@charges
            b = np.cov(g, np.diff(value))[0, 1]/np.var(g, ddof=1)
            self.assertTrue(lower <= b <= upper)

    def test_archive(self):
        v = s.validate(s.read(s.OUT))
        self.assertAlmostEqual(v['output']['offset'], 1529/2950)
        self.assertAlmostEqual(v['fees'][1]['gm_recomputed'], 100*(1-5773.94/4282.80))
        self.assertAlmostEqual(v['early']['reported_change_t'], 16.7)
        self.assertAlmostEqual(v['trial']['capacity_pct'], 44.16)
        self.assertGreater(v['trial']['shortfall_t_at34'], 16.)
        self.assertLess(v['coverage']['fixed_input']['max_early_share'], .14)
        self.assertTrue(all(x['mean_example'] > 0 for x in v['results']))
        self.assertEqual(len(v['lag_checks']), 24)
