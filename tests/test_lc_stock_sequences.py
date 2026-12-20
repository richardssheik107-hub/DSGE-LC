"""Contiguous histories and independent all-column stock allocation certificates."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import stock_sequences as ss


def full_problem(stock, lo, hi, ratios, loss):
    """Variables are common weights, represented stocks x and distance d.

    Use all columns from the start. Eliminate the nonnegative remainder
    via b = stock - x, and impose pairwise differences directly.
    """
    m, n = ratios.shape
    d = np.zeros(m+n+1)
    d[-1] = 1
    constraints, rhs = [], []
    for t in range(n):
        lower, upper = np.zeros_like(d), np.zeros_like(d)
        lower[:m], lower[m+t] = lo[t]*ratios[:, t], -1
        upper[:m], upper[m+t] = -hi[t]*ratios[:, t], 1
        constraints.extend([lower, upper])
        rhs.extend([0., 0.])
        for j in range(n):
            if t == j or (loss == 'step' and abs(j-t) != 1):
                continue
            # stock[t] - x[t] - stock[j] + x[j] <= d
            delta = -d
            delta[m+t], delta[m+j] = -1., 1.
            constraints.append(delta)
            rhs.append(stock[j]-stock[t])
    limits = [(0., None)]*m + [(0., v) for v in stock] + [(0., None)]
    result = linprog(d, A_ub=constraints, b_ub=rhs, bounds=limits, method='highs-ipm',
                     options={'primal_feasibility_tolerance': 1.e-9,
                              'dual_feasibility_tolerance': 1.e-9})
    if not result.success:
        raise AssertionError(result.message)
    return result.fun


class ContiguousHistories(unittest.TestCase):
    @staticmethod
    def synthetic():
        def pair(free):
            return np.stack((free, free+0.25), axis=-1)

        fresh = pair(1.+100*np.arange(32)[:, None]+np.arange(69))
        other = pair(5000.+100*np.arange(3)[:, None]+np.arange(29))
        forks = pair(10000.+np.arange(32*28*16).reshape(32, 28, 16))
        # Select branch 0 in each period. Its resulting window must duplicate the history.
        forks[:, :, 0] = fresh[:, 35:63]
        return [fresh, other], forks

    def test_ordinary_and_terminal_forks_include_all_starts(self):
        parts, forks = self.synthetic()
        for n in [2, 8, 17, 27]:
            windows = ss.windows(parts, forks, n)
            expected = np.array([path[t:t+n].T for part in parts for path in part
                                 for t in range(len(path)-n+1)])
            np.testing.assert_array_equal(windows[:len(expected)], expected)
            tails = windows[len(expected):].reshape(32, 28, 16, 2, n)
            np.testing.assert_array_equal(tails[..., -1], forks)
            for j in range(28):
                last = 35+j
                history = parts[0][:, last-n+1:last+1, :].transpose(0, 2, 1)
                np.testing.assert_array_equal(tails[:, j, 0], history)
                prefix = np.broadcast_to(history[:, None, :, :-1], (32, 16, 2, n-1))
                np.testing.assert_array_equal(tails[:, j, :, :, :-1], prefix)

    def test_invalid_lengths_and_decisions(self):
        parts, forks = self.synthetic()
        for n in (1, 28):
            with self.assertRaises(ValueError):
                ss.windows(parts, forks, n)
        for invalid in ([0., 1.], [2., 1.], [1., 1.], [1., np.nan]):
            forks[-1, -1, -1] = invalid
            with self.assertRaises(ValueError):
                ss.windows(parts, forks, 8)


class StockSequenceLP(unittest.TestCase):
    def compare(self, stock, lo, hi, ratios, loss):
        s, low, high, R = [np.asarray(x, float) for x in (stock, lo, hi, ratios)]
        oracle = full_problem(s, low, high, R, loss)
        report, (b, volume, y, ids, k) = ss.optimize(s, low, high, R, loss)
        tol = ss.PLAN['tolerance']
        self.assertLessEqual(report['lower'], oracle+1.e-8)
        self.assertAlmostEqual(report['value'], oracle, delta=tol)
        self.assertLess(abs(report['lower']-report['value']), tol)
        self.assertLess(report['residual'], tol)
        self.assertEqual(report['columns'], len(R))
        self.assertEqual(report['used'], len(set(ids)))
        self.assertEqual(len(k), len(ids))
        self.assertTrue(np.all(k > 0))
        self.assertAlmostEqual(k.sum(), report['scale'], delta=tol)
        self.assertTrue(np.all(b >= -tol) and np.all(b <= s+tol))
        self.assertTrue(np.all(volume >= low) and np.all(volume <= high))
        np.testing.assert_allclose(y, k@R[ids], rtol=0., atol=tol)
        np.testing.assert_allclose(s, b+volume*y, rtol=0., atol=tol)
        attained = max(b)-min(b) if loss == 'range' else max(abs(np.diff(b)))
        self.assertAlmostEqual(attained, oracle, delta=tol)
        return report

    def test_non_extreme_column_must_enter(self):
        ratios = [[1, 1, 1], [5, 5, 5], [1.5, 2.5, 3.5]]
        for loss in ('range', 'step'):
            fit = self.compare(ratios[-1], np.ones(3), np.ones(3), ratios, loss)
            self.assertGreater(fit['iterations'], 1)
            self.assertEqual(fit['considered'], 3)
            self.assertAlmostEqual(fit['value'], 0.)

    def test_reprice_until_both_hidden_windows_enter(self):
        # Coordinate extrema alone only supply constant profiles. Each of the
        # last two profiles is essential, and only one can enter per iteration.
        R = np.array([[.5, .5, .5], [5., 5., 5.], [3., 1., 1.], [1., 1., 3.]])
        args = ([4., 2., 4.], np.ones(3), np.ones(3), R)
        for loss in ('range', 'step'):
            with patch.dict(ss.PLAN, add=1, maxiter=2):
                with self.assertRaisesRegex(ValueError, 'Column limit'):
                    ss.optimize(*args, loss)
            with patch.dict(ss.PLAN, add=1):
                fit = self.compare(*args, loss)
            self.assertEqual(fit['iterations'], 3)
            self.assertEqual(fit['used'], 2)
            self.assertAlmostEqual(fit['value'], 0.)

    def test_opposing_trend_all_remainder(self):
        for loss, value in [('range', 3.), ('step', 2.)]:
            fit = self.compare([5, 3, 2], np.ones(3), np.ones(3), [[1, 2, 4]], loss)
            self.assertAlmostEqual(fit['value'], value)
            self.assertEqual(fit['used'], 0)

    def test_fixed_loading_is_not_month_by_month_selection(self):
        # Counting free, physical, free would permit a spurious exact fit
        # for [1, 2, 1]. A fixed split between constant profiles cannot do so.
        for loss in ('range', 'step'):
            fit = self.compare([1, 2, 1], np.ones(3), np.ones(3), [[1]*3, [2]*3], loss)
            self.assertAlmostEqual(fit['value'], 1.)

    def test_fixed_mixture_can_improve_over_single_window(self):
        s = [4., 2., 4.]
        R = [[1., 1., 3.], [3., 1., 1.]]
        for loss in ('range', 'step'):
            narrow = self.compare(s, np.ones(3), np.ones(3), R[:1], loss)
            broad = self.compare(s, np.ones(3), np.ones(3), R, loss)
            self.assertGreater(narrow['value'], 0.)
            self.assertAlmostEqual(broad['value'], 0.)

    def test_all_columns_with_uncertain_outputs(self):
        rng = np.random.default_rng(170627)
        for n in [2, 5, 8, 11]:
            s = rng.uniform(.3, 1.8, n)
            lo = rng.uniform(.5, 1., n)
            hi = lo+rng.uniform(.01, .2, n)
            R = rng.uniform(.5, .9, (71, n))
            for loss in ('range', 'step'):
                exact = self.compare(s, lo, lo, R, loss)
                wide = self.compare(s, lo, hi, R[::-1], loss)
                self.assertLessEqual(wide['value'], exact['value']+1.e-8)

    def test_reject_bad_input(self):
        for s, lo, hi, ratios, loss in [
                ([1, 2], [1, 1], [1, .9], [[1, 2]], 'range'),
                ([1, 2], [1, 1], [1, 2], [[0, 2]], 'step'),
                ([1, 2], [1, 1], [1, 2], [[1, np.nan]], 'range'),
                ([1, 2], [1, 1], [1, 2], [[1, 2]], 'other')]:
            with self.assertRaises(ValueError):
                ss.optimize(s, lo, hi, np.asarray(ratios), loss)


class PublicStockSequences(unittest.TestCase):
    def test_public_certificate_and_window_counts_with_multiplicity(self):
        audit = ss.validate(ss.read(ss.OUT))
        sizes = [len(path) for _, tape in ss.bridge.replay.check.design().values()
                 for path in tape]
        self.assertEqual(sum(sizes), 41752)
        for name, n in ss.PLAN['panels'].items():
            base = sum(t-n+1 for t in sizes+[69]*160)
            total = 2*(base+32*28*16)
            for view, multiplier in [('plant', 1), ('mix', 2)]:
                for metric in ['range', 'step']:
                    r = audit['panels'][name][view][metric]
                    self.assertEqual(r['columns'], total*multiplier)
                    self.assertGreater(r['lower'], 0.)
                    self.assertLessEqual(r['lower'], r['value']+1.e-10)

    def test_drift_in_public_counts_and_bounds(self):
        audit = ss.read(ss.OUT)
        for field in ['columns', 'lower', 'residual', 'considered']:
            bad = deepcopy(audit)
            r = bad['panels']['monthly']['mix']['range']
            r[field] += 1 if field != 'considered' else r['columns']
            with self.assertRaises(ValueError):
                ss.validate(bad)


if __name__ == '__main__':
    unittest.main()
