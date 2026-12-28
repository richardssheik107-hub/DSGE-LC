"""Public identities only. No private inputs in these tests."""
import unittest
from itertools import product
from math import log

import numpy as np

from scripts.lc_evidence import postholiday as ph
from scripts.lc_evidence import postholiday_precision as pp
from scripts.lc_evidence.record import months, read


class TestPriceOutput(unittest.TestCase):
    def test_links_and_public_numbers(self):
        ph.ledger()
        ph.check(read(ph.CAT/'summary.json'))

    def test_endpoint_and_expansion_flags(self):
        t = np.array([k for k in months('2024-08', '2026-06') if k != '2025-04'])
        flags, _ = ph.subsets(t, ph.ledger()[0], np.isin(t, ['2024-11', '2025-02']))
        self.assertEqual(t[flags['both']].tolist(), ['2024-11', '2024-12', '2025-09', '2025-10'])
        self.assertEqual(t[flags['both_no_expansion']].tolist(), ['2025-09', '2025-10'])
        self.assertTrue(flags['regular'][list(t).index('2025-08')])
        self.assertEqual(int(flags['regular'].sum()), 9)

    def test_one_endpoint_one_rate(self):
        dates = ['2025-02', '2025-03']
        r = dict(zip(['2025-01', *dates], [30., 50., 70.]))
        bounds = ph.rate_bounds(dates, r, [2., 3.])
        actual = [2*log((50+y)/(30+x))+3*log((70+z)/(50+y))
                  for x, y, z in product([-.5, .5], repeat=3)]
        np.testing.assert_allclose(bounds, [min(actual), max(actual)])

    def test_constant_total_and_constant_line(self):
        def row(x, y, z):
            return dict(sc_t=x, mica_t=y, salt_t=z, total_t=x+y+z,
                        sc_pct=60, mica_pct=30, salt_pct=70)
        weights, parts, q, _, _ = ph.decomposition(
            ['2025-08'], {'2025-07': row(40, 20, 30), '2025-08': row(30, 30, 30)})
        self.assertTrue(np.isfinite(weights).all())
        np.testing.assert_allclose(parts[0], [-100/9, 100/9, 0])
        self.assertEqual(q[0], 0.)

    def test_independent_redraw_is_not_a_path(self):
        # Three dates with two equal-weight paired shocks at each date.
        x = np.array([[1., 2.], [-2., 3.], [7., 1.]])
        y = np.array([[0., 3.], [-1., 6.], [4., 1.]])
        between = ph.cov(x.mean(1), y.mean(1))
        within = np.mean([ph.cov(p, q) for p, q in zip(x, y)])
        draws = [ph.cov(x[np.arange(3), j], y[np.arange(3), j]) for j in product([0, 1], repeat=3)]
        self.assertAlmostEqual(np.mean(draws), between+2*within/3)
        self.assertAlmostEqual(ph.cov(x.ravel(), y.ravel()), between+within)

    def test_joint_rounding(self):
        a, b = pp.inferred_bases([9., 11.], [30., 31.], [-.1, .1], [.05, .15])
        self.assertLess(a[1], b[0])
        r = read(ph.CAT/'precision.json')
        self.assertEqual(r['core_sha256_lf'], ph.digest(ph.CAT/'summary.json', True))
        self.assertEqual(r['survey_sha256_lf'], ph.digest(ph.sr.SCHEDULE, True))
        self.assertFalse(r['common_base_possible'])
        for v in r['samples'].values():
            lo, hi = v['level_only']
            a, b = v['fixed_printed_may']
            self.assertTrue(lo <= a <= v['point'] <= b <= hi)

    def test_shared_output_endpoints(self):
        d = ['2024-08', '2024-09']
        p = np.array([-1., 2.])
        v = {'2024-07': [8., 9.], '2024-08': [9., 11.], '2024-09': [8., 10.]}
        vals = [ph.cov(p, 100*np.diff(np.log(np.array(x)/[31, 31, 30]))) for x in product(*v.values())]
        np.testing.assert_allclose(pp.precision(d, p, v), [min(vals), max(vals)])

    def test_clock_and_aggregation(self):
        data = read(ph.CAT/'summary.json')
        for row in data['samples'].values():
            c = row['timing']['clock_change']
            by_day = row['timing']['ranks']
            for k in ('total', 'plan', 'execution'):
                self.assertAlmostEqual(by_day['10'][k]-by_day['1'][k],
                                       c['current'][k]+c['previous_base'][k])
            routes = row['routes']
            self.assertAlmostEqual(row['daily']['total'], routes['primary']+
                                   routes['recycling_mix']+routes['source_gap'])
            for key in ph.ROUTES:
                v = routes[key]
                self.assertAlmostEqual(v['contribution'], v['rate']+v['implied_scale'])
                self.assertLessEqual(v['rate_bounds'][0], v['rate'])
                self.assertGreaterEqual(v['rate_bounds'][1], v['rate'])
            self.assertEqual(row['drop_two']['trials'], row['n']*(row['n']-1)//2)


if __name__ == '__main__':
    unittest.main()
