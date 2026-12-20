"""Portable checks on the line measurement assumptions, not the private market rerun."""
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import line_observation as o
from scripts.lc_evidence.record import read


class LineObservation(unittest.TestCase):
    def test_headcount(self):
        self.assertFalse(o.possible(47, 39))
        self.assertTrue(o.possible(46, 39))
        self.assertTrue(o.possible(12, 8))  # 1/8 is a tie, either side allowed
        self.assertTrue(o.possible(13, 8))
        for k, n in product(range(1, 100, 3), range(1, 101, 2)):
            self.assertEqual(o.possible(k, n),
                             any(2*abs(100*a-k*n) <= n for a in range(n+1)))

    def test_interval_sd(self):
        lo = np.array([1., .5, 3., 2., 4., 2.1])
        hi = lo + np.arange(1., 7.)*.04
        lower, upper = o.sd_box(lo, hi)
        values = [np.std(np.diff(path), ddof=1) for path in product(*zip(lo, hi))]
        self.assertAlmostEqual(upper, max(values), places=12)
        self.assertLessEqual(lower, min(values)+1e-10)
        # For three levels the SD reduces to absolute second difference / sqrt(2).
        self.assertAlmostEqual(o.sd_box(lo[:3], hi[:3])[0],
                               (lo[2]+lo[0]-2*hi[1])/np.sqrt(2))
        self.assertLess(o.sd_box(np.arange(4.), np.arange(4.)+.1)[0], 1e-10)
        with self.assertRaises(ValueError):
            o.sd_box(hi, lo)

    def test_shared_rounding(self):
        y = np.array([1., 1.1, 1.03, 1.2, 1.3, 1.18])
        r = np.array([.6, .65, .62, .7, .8, .78])
        p = np.array([.15, -.23, .25, .28, -.07])
        low, high = r-.005, r+.005
        v = o.compare(p, p[::-1], y, r, low, high)
        q = np.diff(np.log(y))
        scores = []
        for path in product(*zip(low, high)):
            w = np.diff(np.log(path))
            b = q-w
            scores.append(np.cov(p, w)[0, 1]/np.std(p, ddof=1)/np.std(q, ddof=1))
            self.assertGreaterEqual(np.corrcoef(w, b)[0, 1], v['offset']['floor']-1e-10)
            self.assertLessEqual(np.std(b)/np.std(q), v['implied']['hi']+1e-10)
        self.assertAlmostEqual(min(scores), v['now']['rate_lo'])
        self.assertAlmostEqual(max(scores), v['now']['rate_hi'])
        self.assertAlmostEqual(o.halfwidth(y, r, v['implied']['hi']), .5)

    def test_time_and_loading(self):
        a = np.zeros((69, 21, 4))
        a[0, 0, 0] = 1
        a[0, 1, 0] = 2
        a[0, 16, 0] = .5
        a[0, 17, 0] = 1.5
        x = o.filters(a)
        self.assertEqual(x.shape, (8, 32, 69, 3))
        self.assertEqual(x[0, 0, 37, 0], 1)
        self.assertEqual(x[1, 0, 37, 0], 0)
        self.assertEqual(x[1, 0, 36, 0], 1)
        self.assertEqual(x[2, -1, 68, 0], 2)
        np.testing.assert_allclose(x[2], x[6]+x[3])
        np.testing.assert_allclose(x[2], x[4]+x[7])
        a[0, 0, 3] = 1.
        with self.assertRaises(ValueError):
            o.filters(a)
        a[0, 0, 3] = 0.
        a[1, 4, 0] = 1.
        with self.assertRaises(ValueError):
            o.filters(a)

    def test_psd_bound(self):
        rng = np.random.default_rng(10)
        z = rng.normal(size=(8, 48, 3))
        bound = o.ceilings(z)
        for _ in range(30):
            A = rng.normal(size=(3, 3))
            p, lag, q = z[:3] @ A
            for key in ('K', 'K_load'):
                b = z[o.STAT.index(key)] @ A
                check = (5*(p*q).sum()-4.5*(lag*q).sum()+.5*(p*p).sum()-(b*b).sum())/(q*q).sum()
                self.assertLessEqual(check, bound[key]+1e-12)
                self.assertLessEqual(bound['diag_'+key], bound[key]+1e-12)

    def test_summary(self):
        v = o.validate(read(o.OUT))
        self.assertEqual(v['market']['count']['incompatible_count'], 14)
        self.assertEqual(v['market']['count']['disjoint_min_above_sample'], 8)
        self.assertEqual(len(v['model']['positive']), 15)
        self.assertGreater(len(v['model']['price_only']), 0)
        main = v['market']['samples']['latest_aggregate_monthly']
        for key in ('K', 'K_load'):
            self.assertLess(main['implied']['hi'], v['model']['full'][key][0])
            self.assertLess(v['model']['same_sign']['offset_'+key][1], main['offset']['floor'])
            self.assertGreater(v['comparisons']['latest_aggregate_monthly'][key+'_gap'], 0)
            self.assertLess(v['comparisons']['single_aggregate_monthly'][key+'_gap'], 0)
            self.assertEqual(v['model']['history']['small_'+key][1], 0)
            self.assertLess(v['leave_one'][key]['conservative'], 32)
