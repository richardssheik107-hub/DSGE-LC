"""Public archived checks and constructed inverse-problem examples. No survey rows."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import market_scale as scale
from scripts.lc_evidence.record import read

ray = scale.ray


class MarketOperators(unittest.TestCase):
    def test_physical_anchors_are_independent_of_financial_positions(self):
        source = ray.cf.cr.cc.sr
        rows = source.validate(read(source.OUT))['cases']
        self.assertEqual(ray.FIELDS, [8, 9, 10, 11, 12, 13, 14, 18, 19, 20])
        for j in ray.PLAN['cells']:
            case = rows[j]['case']
            model = source.Starts(case)
            # A coordinate of one means one of the original signs. Demand
            # shifts a latent index, so this is not a demand percentage.
            self.assertEqual(case['schedule'], 'current')
            self.assertEqual(case['scale'], 1.)
            self.assertEqual(model.eps.shape, (16, 4))
            self.assertEqual(len(np.unique(model.eps, axis=0)), 16)
            np.testing.assert_array_equal(abs(model.eps), np.ones((16, 4)))
            np.testing.assert_allclose(model.prob, np.full(16, 1/16))
            np.testing.assert_allclose(model.p.shock_scales, np.full(4, .01))
            # The pulse construction shifts the holdings in its center. Recheck
            # all ten physical quantities at a nonzero, clearing portfolio.
            h = np.array([[.15, -.1, -.05]])
            x = model.center[None].copy()
            x[:, model.hslice] = h[:, :2]
            z = model.recover(x, model.positive_anchor[None], h)
            available = z['delivered']-z['earmarked']-z['client']
            expected = np.concatenate([
                z['inv'], z['hurry'],
                (1-model.share)*available-model.tau*(1-model.e)*z['due'],
                z['own']-z['earmarked'], z['capacity']-z['q'], z['ds'],
                z['fee']-model.share*model.u*z['hurry'],
                z['active']-z['q'], z['capacity']-z['active'], z['j']])
            self.assertTrue(np.all(expected > 0))
            np.testing.assert_allclose(ray.anchor(case), expected, atol=1.e-13, rtol=0.)

    def test_prehistory_and_last_month_by_direct_superposition(self):
        rng = np.random.default_rng(64036)
        y = np.zeros((69, 21, 4))
        y[:, :, :3] = rng.normal(size=(69, 21, 3))*.0001
        base = np.arange(1., 11.)
        u, links = ray.matrices(y, base)
        signals = np.zeros((64, 3))
        for t in (0, 35, 36, 37, 63):
            signals[t] = rng.normal(size=3)
        idx = [0, 1, 15, *ray.FIELDS]
        expected = np.zeros((len(idx), 64))
        for t in range(64):
            for k in range(t+1):
                expected[:, t] += y[t-k, idx, :3] @ signals[k]
        np.testing.assert_allclose(scale.convolution(y, signals, idx), expected, atol=1.e-15)
        np.testing.assert_allclose(u @ signals.ravel(), expected[:3, 36:], atol=1.e-15)
        np.testing.assert_allclose(links @ signals.ravel(), expected[3:]/base[:, None], atol=1.e-15)
        self.assertEqual(u.shape, (3, 28, 192))
        self.assertEqual(links.shape, (10, 64, 192))

    def test_non_neutral_fourth_innovation_and_noninterior_support(self):
        y = np.zeros((69, 21, 4))
        a = np.ones(10)
        for i in [0, 1, 15, *ray.FIELDS]:
            bad = y.copy()
            bad[1, i, 3] = .01
            with self.assertRaises(ValueError):
                ray.matrices(bad, a)
        y[0, 8, :2] = [.5, -.5]
        with self.assertRaises(ValueError):
            ray.matrices(y, a)
        with self.assertRaises(ValueError):
            ray.matrices(y[:-1], a)
        with self.assertRaises(ValueError):
            scale.convolution(y, np.ones((63, 3)), [0])


class AnalyticExamples(unittest.TestCase):
    def setUp(self):
        # Three independent unit contemporaneous responses with one physical
        # margin 1 - shock_P/2. All other slopes and lags vanish.
        self.base = np.arange(3., 13.)
        self.y = np.zeros((69, 21, 4))
        self.y[0, [0, 1, 15], [0, 1, 2]] = 1.
        self.y[0, 8, 0] = -self.base[0]/2
        self.geometry = ray.matrices(self.y, self.base)
        self.t = np.arange(28)
        alt = 2*(self.t % 2)-1
        self.prices = np.diff(3.*alt)
        q, k = 17+5.*alt, 11+9.*alt
        self.box = (q-.5, q+.5, k-1, k+1)

    def fraction(self, tag, radius, constrain=False):
        E, A = ray.program(*self.geometry, self.prices, self.box, tag)
        active = list(range(10)) if constrain else []
        return ray.optimize(E, A, self.geometry[1], radius, active)[0]

    def amplitude(self, tag, constrain=False, drift=False):
        return scale.solve(self.y, self.base, self.prices, self.box, tag, drift, constrain, self.geometry)

    def test_primal_and_dual_on_each_observable_set(self):
        # Free offsets imply half the uncovered span of each log series.
        # For Q the span is 10 - 2*.5, for K it is 18 - 2*1.
        for tag, expected in [('P', 3.), ('PQ', 4.5), ('PQK', 8.)]:
            amp, x = self.amplitude(tag)
            unit = self.fraction(tag, 1.)
            for key in ('upper', 'lower'):
                self.assertAlmostEqual(amp[key], expected, places=9)
            for key in ('value', 'upper'):
                self.assertAlmostEqual(unit[key], 1/expected, places=9)
            self.assertAlmostEqual(abs(x[:192]).max()*scale.PLAN['scale'], expected)
            self.assertAlmostEqual(self.fraction(tag, expected)['value'], 1.)
            self.assertAlmostEqual(self.fraction(tag, 1000.)['value'], 1.)
            self.assertLess(max(amp['lp'], amp['replay'], unit['error']), 1.e-9)
        # Arbitrary changes to the level units must disappear into intercepts.
        self.box = tuple(x+c for x, c in zip(self.box, (120., 120., -90., -90.)))
        self.assertAlmostEqual(self.amplitude('PQK')[0]['upper'], 8.)
        self.assertAlmostEqual(self.fraction('PQK', 1.)['value'], .125)

    def test_constraint_and_saturation_are_not_reciprocal(self):
        # To span six with a ceiling of +2, the trough must reach -4.
        plain, _ = self.amplitude('P')
        guarded, _ = self.amplitude('P', True)
        self.assertIn('free', plain['violated'])
        self.assertFalse(guarded['violated'])
        self.assertAlmostEqual(guarded['lower'], 4.)
        self.assertAlmostEqual(guarded['upper'], 4.)
        self.assertAlmostEqual(self.fraction('P', 3., True)['value'], 5/6)
        self.assertAlmostEqual(self.fraction('P', 4., True)['value'], 1.)
        self.prices /= 6
        self.assertAlmostEqual(self.amplitude('P')[0]['upper'], .5)
        self.assertAlmostEqual(self.fraction('P', 1.)['value'], 1.)

    def test_full_ray_can_be_infeasible_even_at_large_support(self):
        # An additional opposite slope forces -2 <= shock_P <= 2.
        self.y[0, 9, 0] = self.base[1]/2
        self.geometry = ray.matrices(self.y, self.base)
        for bound in (1000., 10000.):
            fit = self.fraction('P', bound, True)
            self.assertAlmostEqual(fit['value'], 2/3)
            self.assertAlmostEqual(fit['upper'], 2/3)
        with self.assertRaises(ValueError):
            self.amplitude('P', True)

    def test_drift_is_one_constant_per_series(self):
        q, k = 1+.5*self.t, 10.-self.t
        self.box = (q, q, k, k)
        self.prices = np.diff(2.*self.t)
        self.assertAlmostEqual(self.amplitude('PQK')[0]['lower'], 27.)
        fit, x = self.amplitude('PQK', True, True)
        self.assertAlmostEqual(fit['upper'], 0.)
        np.testing.assert_allclose(x[-6:-1], [1., 10., 2., .5, -1.], atol=1.e-10)
        self.prices[4] += .5
        self.assertGreater(self.amplitude('PQK', True, True)[0]['lower'], 0.)

    def test_bad_design_and_independent_replay_mismatch(self):
        with self.assertRaises(ValueError):
            ray.program(*self.geometry, self.prices[:-1], self.box, 'P')
        with self.assertRaises(ValueError):
            ray.program(*self.geometry, self.prices, self.box[::-1], 'PQK')
        with self.assertRaises(ValueError):
            ray.program(*self.geometry, self.prices, self.box, 'PK')
        # Optimize with a good matrix and replay using a different response.
        self.y[0, 0, 0] *= 2
        with self.assertRaisesRegex(ValueError, 'Independent convolved levels'):
            self.amplitude('P')

    def test_spoiled_dual_certificate_is_rejected(self):
        original = ray.linprog

        def corrupt_dual(*args, **kw):
            result = original(*args, **kw)
            result.eqlin.marginals[:] = 0.
            return result

        with patch.object(ray, 'linprog', corrupt_dual), self.assertRaises(ValueError):
            self.fraction('P', 1.)
        with patch.object(scale, 'linprog', corrupt_dual), self.assertRaises(ValueError):
            self.amplitude('P')


class MarketPublication(unittest.TestCase):
    def test_all_archived_pairs(self):
        direct = ray.validate(read(ray.OUT))
        inverse = scale.validate(read(scale.OUT))
        self.assertEqual(len(direct['cases']), 22)
        self.assertEqual(ray.PLAN['sets']['all'][1], list(range(10)))
        results, intervals = [], []
        for a, b in zip(direct['cases'], inverse['cases'], strict=True):
            self.assertEqual((a['rule'], a['id']), (b['rule'], b['id']))
            for m in ('P', 'PQ', 'PQK'):
                fit, target = a['fit'][m], b['fits'][m]
                unit = fit['unit']
                self.assertTrue(0 < unit['value'] < 1.)
                self.assertAlmostEqual(fit['all']['value'], 1.)
                self.assertAlmostEqual(fit['larger']['value'], 1.)
                for item in fit.values():
                    self.assertTrue(0 <= item['error'] < 1.e-6)
                    self.assertTrue(-1.e-7 <= item['upper']-item['value'] <= 1.e-6)
                    self.assertTrue(all(0 <= t < 64 for t in item['binding'].values()))
                    results.append(item)
                # Only these untruncated homogeneous programs are reciprocal.
                plain = target['raw']['unrestricted']
                self.assertAlmostEqual(unit['value']*plain['upper'], 1., delta=1.e-6)
                for spec in target.values():
                    for item in spec.values():
                        self.assertTrue(0 <= item['lp'] < 1.e-6)
                        self.assertTrue(0 <= item['replay'] < 1.e-6)
                        self.assertTrue(0 < item['lower'] <= item['upper']+1.e-6 < 1000.)
                        self.assertLess(abs(item['upper']-item['lower']), 1.e-6)
                        self.assertLessEqual(set(item['violated']), set(ray.NAMES))
                        intervals.append(item)
                    self.assertFalse(spec['physical']['violated'])
                    self.assertLess(spec['unrestricted']['upper'], spec['physical']['lower'])
        self.assertEqual((len(results), len(intervals)), (528, 264))
        self.assertAlmostEqual(min(x['lower'] for x in intervals), 113.4695963, places=5)
        self.assertAlmostEqual(max(x['upper'] for x in intervals), 368.8886781, places=5)

    def test_archive_mismatch(self):
        direct, inverse = read(ray.OUT), read(scale.OUT)
        a = deepcopy(direct)
        a['cases'][0]['fit']['PQ']['unit']['upper'] += .01
        with self.assertRaises(ValueError):
            ray.validate(a)
        b = deepcopy(inverse)
        b['cases'][0]['fits']['PQK']['raw']['physical']['violated'] = ['free']
        with self.assertRaises(ValueError):
            scale.validate(b)
        c = deepcopy(inverse)
        c['cases'][0]['fits']['P']['raw']['unrestricted'].update(upper=120., lower=120.)
        with self.assertRaises(ValueError):
            scale.validate(c)


if __name__ == '__main__':
    unittest.main()
