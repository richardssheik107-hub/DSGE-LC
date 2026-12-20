"""Check the eliminated stock program against an LP with explicit monthly stocks."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import stock_bridge as bridge
from scripts.lc_evidence.record import read


def monthly_lp(s, lower, upper, mode, metric, calendar=None):
    """Represented stock + residual = report, in each month separately.

    Minimize either an upper bound on all adjacent changes, or the width of
    a common strip [bottom, bottom + width]. No pairwise elimination.
    """
    # Keep the equality and inequality coefficients of comparable size when
    # reading tonne levels. Convert the optimum back to the caller's units.
    unit = max(np.max(abs(s)), np.max(abs(upper)))
    s, lower, upper = (v/unit for v in (s, lower, upper))
    n = len(s)
    t = np.arange(n) if calendar is None else np.asarray(calendar, float)
    eye = np.eye(2*n+3)
    amount, remainder = eye[:n], eye[n:2*n]
    k, bottom, value = eye[-3:]
    limits = [amount-upper[:, None]*k, lower[:, None]*k-amount]
    if metric == 'range':
        limits.extend([bottom-remainder, remainder-bottom-value])
    else:
        change = np.diff(remainder, axis=0)
        span = np.diff(t)[:, None]*value
        limits.extend([change-span, -change-span])
    A = np.vstack(limits)
    pos, free = (0., None), (None, None)
    bounds = [pos]*n+[free if mode == 'signed' else pos]*n
    bounds.extend([(1., 1.) if mode == 'same' else pos, free, pos])
    opt = linprog(value, A_ub=A, b_ub=np.zeros(len(A)), A_eq=amount+remainder, b_eq=s,
                  bounds=bounds, method='highs-ipm',
                  options={'primal_feasibility_tolerance': 1.e-9,
                           'dual_feasibility_tolerance': 1.e-9})
    if opt.status == 2:
        return None
    if not opt.success:
        raise AssertionError(opt.message)
    return float(opt.fun*unit)


class MonthlyReconstruction(unittest.TestCase):
    def check(self, s, lo, hi, mode, metric, t=None):
        target = monthly_lp(s, lo, hi, mode, metric, t)
        fit, path = bridge.solve(s, lo, hi, mode, metric, t)
        if target is None:
            self.assertEqual(mode, 'same')
            self.assertIsNone(path)
            self.assertIsNone(fit['value'])
            self.assertAlmostEqual(fit['excess'], max(lo-s))
            return fit
        self.assertAlmostEqual(fit['value'], target, delta=1.e-7)
        self.assertTrue(0 <= fit['proof'] < bridge.PLAN['tolerance'])
        k = fit['scale']
        self.assertGreaterEqual(k, 0.)
        if mode == 'same':
            self.assertAlmostEqual(k, 1.)
        if mode != 'signed':
            self.assertGreaterEqual(min(path), -1.e-8)
        self.assertTrue(np.all(s-path >= k*lo-1.e-8))
        self.assertTrue(np.all(s-path <= k*hi+1.e-8))
        elapsed = np.ones(len(s)-1) if t is None else np.diff(t)
        observed = np.ptp(path) if metric == 'range' else max(abs(np.diff(path))/elapsed)
        self.assertAlmostEqual(observed, target, delta=1.e-7)
        return fit

    def test_wide_middle_interval_requires_one_shared_monthly_value(self):
        # Allowed remainders are [1,2], [1,9], [8,10]. Both neighboring
        # pairs intersect separately, yet the full path must move six.
        s = np.array([4., 10., 12.])
        lo, hi = np.array([2., 1., 2.]), np.array([3., 9., 4.])
        for metric, target in [('range', 6.), ('step', 3.)]:
            self.assertAlmostEqual(self.check(s, lo, hi, 'same', metric)['value'], target)
        t = np.array([0, 1, 4])
        self.assertAlmostEqual(self.check(s, lo, hi, 'same', 'step', t)['value'], 1.5)
        self.assertAlmostEqual(self.check(s, lo, hi, 'same', 'range', t)['value'], 6.)

    def test_fixed_scale_infeasibility_and_negative_offset(self):
        s = np.array([1., 3., 5.])
        x = np.array([1., 2., 3.])
        for metric, movement in [('range', 2.), ('step', 1.)]:
            self.check(s, x+.5, x+1., 'same', metric)
            fit = self.check(s, x, x, 'scaled', metric)
            self.assertAlmostEqual(fit['scale'], 1.)
            self.assertAlmostEqual(fit['value'], movement)
            # Free signed offset -1 allows s = 2*x-1 exactly.
            flex = self.check(s, x, x, 'signed', metric)
            self.assertAlmostEqual(flex['value'], 0.)
            self.assertAlmostEqual(flex['scale'], 2.)
            # The relaxed coefficient can be zero. Do not force a positive floor.
            opposite = self.check(s[::-1], x, x, 'signed', metric)
            self.assertAlmostEqual(opposite['scale'], 0.)

    def test_random_panels_all_designs_against_explicit_lp(self):
        rng = np.random.default_rng(2026122069)
        for n in (2, 3, 8, 17, 27):
            t = np.cumsum(rng.integers(1, 4, size=n))
            lo = rng.uniform(.1, 1., n)
            hi = lo+rng.uniform(0., .5, n)
            for s in (rng.uniform(.03, 1.4, n), lo+rng.uniform(.02, 1.1, n)):
                for mode in bridge.PLAN['offsets']:
                    for metric in bridge.PLAN['metrics']:
                        self.check(s, lo, hi, mode, metric, t)

    def test_direct_program_unit_conversion(self):
        s = np.array([4., 11., 5., 3., 12.])
        lo = np.array([1., 3., 1., 2., 5.])
        hi = lo+.4
        for metric in ('range', 'step'):
            base = monthly_lp(s, lo, hi, 'signed', metric)
            tonnes = monthly_lp(s*1.e4, lo*1.e4, hi*1.e4, 'signed', metric)
            self.assertAlmostEqual(tonnes/1.e4, base, delta=1.e-9)

    def test_bad_design_and_invalid_dual(self):
        a = np.array([1., 2., 3.])
        s = np.array([2., 4., 8.])
        for field in (a[:2], np.array([1., 0., 1.]), np.array([np.nan, 1., 2.])):
            with self.assertRaises(ValueError):
                bridge.solve(field, a, a, 'same', 'step')
        for calendar in ([0, 1, 1], [1, 4, 2], [1, 3], [0, 1, np.inf]):
            with self.assertRaises(ValueError):
                bridge.solve(s, a, a, 'signed', 'range', calendar)
        with self.assertRaises(ValueError):
            bridge.solve(s, a+1, a, 'scaled', 'range')
        with self.assertRaises(ValueError):
            bridge.solve(s, a, a, 'same', 'variation')

        def erase_dual(*args, **kw):
            opt = linprog(*args, **kw)
            opt.ineqlin.marginals[:] = 0.
            return opt
        with patch.object(bridge, 'linprog', erase_dual):
            with self.assertRaisesRegex(ValueError, 'Dual bound'):
                bridge.solve(s, a, a, 'same', 'range')


class InventoryMeasurement(unittest.TestCase):
    def test_ownership_and_output_scaling(self):
        data = dict(inv=[1., 4.], earmarked=[3., 2.], client=[3., 2.],
                    physical=[7., 8.], q=[10., 20.])
        np.testing.assert_allclose(bridge.inventory(data), [[.1, .2], [.4, .3], [.7, .4]])
        for bad in [dict(physical=[7., 9.]), dict(q=[10., 0.]), dict(q=[1.]),
                    dict(client=[2., 1.], physical=[6., 7.]), dict(inv=[np.nan, 1.])]:
            with self.assertRaises(ValueError):
                bridge.inventory(dict(data, **bad))

    def test_rounding_normalization_and_leave_one_original_spacing(self):
        s = np.array([4., 11., 5., 3., 12.])
        q = np.array([2., 3., 2., 4., 5.])
        r = np.full(5, .1)
        index = np.arange(5)
        bands = {'plant': [.3, .4]}
        rows = []
        report = bridge.compare(index, q, r, s, bands, rows, 'toy', 'toy')['plant']
        low, high = .3*(q-r), .4*(q+r)
        self.assertEqual((report['under'], report['over']), (5, 0))
        self.assertAlmostEqual(report['largest'], max((s-high)/s))
        self.assertEqual(len(rows), 5*3*2)
        for record in rows:
            j, k = record['month'], record['scale']
            self.assertAlmostEqual(record['low'], low[j])
            self.assertAlmostEqual(record['high'], high[j])
            self.assertAlmostEqual(record['represented']+record['remainder'], s[j])
            self.assertTrue(k*low[j]-1.e-8 <= record['represented'] <= k*high[j]+1.e-8)
        for metric in bridge.PLAN['metrics']:
            full = report['fits']['signed'][metric]
            self.assertAlmostEqual(full['value'], monthly_lp(s, low, high, 'signed', metric)/s.mean())
            correct, compressed = [], []
            for j in index:
                keep = index[index != j]
                args = (s[keep], low[keep], high[keep], 'signed', metric)
                correct.append(monthly_lp(*args, keep)/s.mean())
                compressed.append(monthly_lp(*args)/s.mean())
            self.assertAlmostEqual(full['drop'], min(correct))
            if metric == 'step':
                self.assertLess(min(correct), min(compressed))


class PublicStockChecks(unittest.TestCase):
    def test_public_coverage_and_remainder_bounds(self):
        v = bridge.validate(read(bridge.OUT))
        for key in ('O114', 'R116'):
            model = v['models'][key]
            self.assertEqual((model['rows'], model['observations']), (43006, 64920))
            self.assertEqual(model['observations'], 32*28*16+16*8*69+41752)
            for panel, n in bridge.PLAN['panels'].items():
                view = model['panels'][panel]
                for name in bridge.PLAN['scopes']:
                    row = view[name]
                    self.assertEqual((row['under'], row['over']), (n, 0))
                    for metric in ('range', 'step'):
                        values = [row['fits'][m][metric] for m in ('same', 'scaled', 'signed')]
                        self.assertTrue(all(z['proof'] < 1.e-7 for z in values))
                        self.assertTrue(all(a['value']+1.e-8 >= b['value']
                                            for a, b in zip(values, values[1:])))
                        if name == 'variable':
                            self.assertAlmostEqual(values[1]['value'], 0.)
                            self.assertAlmostEqual(values[2]['value'], 0.)
                plant = view['plant']['fits']['signed']
                if panel.startswith('weekly'):
                    self.assertGreater(plant['range']['drop'], .41)
                    self.assertGreater(plant['step']['drop'], .05)
                if panel == 'renamed':
                    self.assertAlmostEqual(plant['range']['value'], 0.)
        main = v['models']['O114']['panels']['weekly_last']['plant']['fits']['signed']
        self.assertAlmostEqual(main['range']['value'], .601004843)
        self.assertAlmostEqual(main['step']['value'], .123006206)
        self.assertNotAlmostEqual(main['range']['scale'], main['step']['scale'])

    def test_tampered_public_results(self):
        prior = read(bridge.OUT)
        for field in ('rows', 'classification', 'drop', 'proof', 'feasibility'):
            v = deepcopy(prior)
            model = v['models']['R116']
            row = model['panels']['monthly']['plant']
            if field == 'rows':
                model['rows'] += 1
            elif field == 'classification':
                model['bands']['variable'][0] *= .9
            elif field == 'drop':
                row['fits']['signed']['step']['drop'] = 1.
            elif field == 'proof':
                row['fits']['signed']['range']['proof'] = .01
            else:
                row['over'] = 1
            with self.assertRaises(ValueError):
                bridge.validate(v)


if __name__ == '__main__':
    unittest.main()
