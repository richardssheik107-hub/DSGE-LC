import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import plan_clock as clock
from scripts.lc_evidence.record import read


class TestPlanClock(unittest.TestCase):
    def test_quote_days_calendar_days_and_missing(self):
        data = [dict(date='2024-02-'+d, P=v) for d, v in
                [('01', '1'), ('18', '2'), ('22', '3'), ('23', ''), ('27', '5')]]
        self.assertEqual(len(clock.windows(data, '2024-02', 0)), 4)
        self.assertEqual(len(clock.windows(data, '2024-02', -7)), 1)
        self.assertEqual(len(clock.windows(data, '2024-02', 3)), 3)
        with self.assertRaises(ValueError):
            clock.windows(data, '2024-02', 5)
        with self.assertRaises(ValueError):
            clock.windows(data, '2024-02', -1)

    def test_all_clock_mixtures_and_rounding_box(self):
        logs = np.array([[1., 1.02], [1.2, 1.18], [1.4, 1.41],
                         [1.22, 1.19], [1.25, 1.26]])
        q = np.array([.2, .15, -.15, .04])
        for sign in (-1., 1.):
            lower, upper = sign*q-.02, sign*q+.02
            g = clock.mix_guard(logs, q, lower, upper)
            for w in np.linspace(0., 1., 61):
                ratio = np.array([w, 1-w])
                for key, y in [('level_mix', np.log(np.exp(logs)@ratio)), ('log_mix', logs@ratio)]:
                    x = clock.center(np.diff(y))
                    den = np.linalg.norm(x)*np.linalg.norm(clock.center(q))
                    worst = min(x@v for v in product(*zip(lower, upper, strict=True)))/den
                    self.assertGreaterEqual(worst, g[key]-1e-10)

    def test_internal_extremum_and_one_weight_for_all_terms(self):
        x, lag = np.array([[1., 0.]]), np.array([[0., 1.]])
        scores = np.array([[[1., 1.], [1., 0.], [0., 1.]]])
        low, high, best, value = clock.intervals(x, lag, scores)
        np.testing.assert_allclose(low, [[1., 0., 0.]])
        np.testing.assert_allclose(high, [[np.sqrt(2.), 1., 1.]])
        self.assertAlmostEqual(best[0, 0], .5)
        self.assertTrue(clock.joint(value, best, np.array([1.2, .7, .7]))[0][0])
        self.assertFalse(clock.joint(value, best, np.array([1.2, .8, .8]))[0][0])
        with self.assertRaises(ValueError):
            clock.intervals(x, -x, scores)

    def test_nonnegative_projection_and_dual(self):
        X = np.diag([1., 2., 3.])
        y = np.array([.3, -.8, .4])
        r = clock.cone(X, y)
        self.assertAlmostEqual(r['upper'], .5)
        self.assertAlmostEqual(r['weights'][1], 0.)
        self.assertAlmostEqual(sum(r['weights']), 1.)

    def test_month_index_matches_direct_convolution(self):
        rng = np.random.default_rng(7)
        ir = rng.normal(size=(69, 4, 7))
        ir[:, 3] = 0.
        ir[:-1, :, 3] = ir[1:, :, 1]
        draws = rng.choice([-1., 1.], (63, 4))
        price, volumes, gap = clock.model_inputs(ir)
        levels = np.array([np.einsum('ijk,ij->k', ir[:k+1], draws[k::-1]) for k in range(63)])
        for i in (0, 1, 2, 12):
            np.testing.assert_allclose(price[i]@draws.ravel(), np.diff(levels[34-i:63-i, 0]))
        np.testing.assert_allclose(volumes[1]@draws.ravel(), levels[34:62, 3]-levels[34:62, 1])
        self.assertLess(gap, 1e-12)
        ir[4, 0, 3] += .1
        with self.assertRaises(ValueError):
            clock.model_inputs(ir)

    def test_crosscheck_separate_evaluator(self):
        v = clock.validate(read(clock.OUT))
        ref = read(clock.VERIFY/'lc_evidence_plan_innovations_20261220.json')
        self.assertEqual(v['market']['rules'][0]['quotes'], 601)
        for row in v['models']:
            other = next(t for t in ref['cases'] if t['tag'] == row['tag'])
            for key in ('now', 'lag'):
                np.testing.assert_allclose(row[key]['ends'][0], other[key]['joint'], atol=1e-12, rtol=0)
            self.assertLess(row['now']['upper'][0], 0.)
            for bound, k in zip(v['market']['guards']['now'][:3], row['now']['long'][-1]['components'],
                                strict=True):
                self.assertGreater(bound['level_mix'], k['upper'])
            self.assertGreater(row['replay']['jointly'], 0)
