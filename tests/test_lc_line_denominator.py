"""Small, portable checks. Local source images and market panels are not bundled."""
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import line_denominator as d
from scripts.lc_evidence.record import read


class LineDenominator(unittest.TestCase):
    def test_fixed_monthly_capacity_is_not_a_daily_rate(self):
        n = len(d.LEVELS)
        c = np.arange(n, dtype=float)*5+100
        q = np.stack((c*.7, c*.1, c*.2, c*.3))
        u = q*100/np.stack((c*1.3, c*.2, c*.3, c*.5))
        l = q*100/u
        z = d.clock_table(dict(C=c, unit=1.e-6), (q, u, l, l))
        self.assertEqual([x['matched'] for x in z if x['clock'] == 'month' and not x['shift']
                          and x['basis'] == 'three'], [n, n])
        self.assertFalse(any(x['matched'] == x['n'] for x in z if x['basis'] == 'all'))

    def test_capacity_does_not_double_count_output(self):
        q = np.array([[90.], [30.], [20.], [10.]])
        u = np.array([[60.], [75.], [50.], [50.]])
        lo, hi = d.implied(q, u)
        chart = dict(C=np.array([100.]), Q=q[0], rate=u[0], unit=.01, pct=.01, open_bar=0)
        out = d.scope((q, u, lo, hi), chart, .12)
        self.assertEqual((out['same_output'], out['three'], out['all']), (1, 1, 0))
        self.assertEqual((out['enough_with_recycle'], out['own_ratio']), (0, 0))
        self.assertEqual(out['rate_matches'], 1)

    def test_projection_vs_independent_joint_linear_program(self):
        rng = np.random.default_rng(54)
        for _ in range(40):
            ql, qh = sorted(rng.uniform(20, 60, 2))
            l, h = sorted(rng.uniform(.2, .8, 2))
            dl, dh = sorted(rng.uniform(5, 50, 2))
            kl, kh = sorted(rng.uniform(35, 120, 2))
            lower, upper = d.joint_bounds((ql, qh), (l, h), (dl, dh), (kl, kh))
            for sign, edge in [(1., lower), (-1., upper)]:
                lp = linprog([sign, 0], A_ub=[[l, -1], [-h, 1], [1, -1], [-1, 1]],
                             b_ub=[0, 0, dh, -dl], bounds=[(kl, kh), (ql, qh)], method='highs')
                self.assertEqual(lp.success, lower <= upper)
                if lp.success:
                    self.assertAlmostEqual(lp.x[0], edge)
        lo, hi = d.joint_bounds((40, 60), (.8, .7), (0, np.inf), (0, np.inf))
        self.assertGreater(lo, hi)

    def test_obscured_or_missing_images_are_not_interpolated(self):
        images = d.extract(np.full((414, 826, 3), 255, np.uint8),
                           np.full((354, 710, 3), 255, np.uint8))
        self.assertTrue(all(np.isnan(a).all() for a in images))

    def test_archive(self):
        v = d.validate(read(d.OUT))
        reports = [z for z in v['editions'] if z['error_pt'] == .12 and z['base'] == 'latest']
        self.assertEqual(len(reports), 7)
        for z in reports:
            self.assertEqual(z['same_output'], z['n'])
            self.assertEqual(z['three'], z['n'])
            self.assertEqual(z['all'] + z['enough_with_recycle'], 0)
        self.assertEqual(reports[-1]['rate_mismatch'], list(range(5)))
        self.assertEqual(reports[-1]['own_agreement'], list(range(4)))
        for z in v['joint']:
            self.assertEqual(z['rejected_common'], [] if z['base'] == 'latest' else [8])
        for item in v['clocks']:
            if item['basis'] == 'all':
                self.assertGreater(item['factor_min'], item['factor_max'])
        self.assertLess(v['window']['three_0.5']['moment']['implied']['hi'],
                        v['filters']['all']['capacity'][0])
