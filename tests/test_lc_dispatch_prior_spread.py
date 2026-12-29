"""Synthetic unit checks for the #774 retrospective spread diagnostic."""
from itertools import product
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_prior_spread as spread


class PriorSpread(unittest.TestCase):
    def test_model_levels_and_expected_logs_are_distinct(self):
        spot = np.array([2., 10.])
        futures = np.array([2.1, 10.1])
        future = np.array([[1.6, 2.8]*4, [8., 12.]*4])
        branch, result = spread.parent_terms(spot, futures, future)
        assert_allclose(branch, np.log((future/spot[:, None]).ravel()))
        mean = future.mean(axis=1)
        self.assertAlmostEqual(result['level_premium_native'], np.mean(mean-futures))
        self.assertAlmostEqual(result['level_premium_relative'], np.mean((mean-futures)/spot))
        self.assertAlmostEqual(result['log_arithmetic_premium'], np.mean(np.log(mean/futures)))
        self.assertGreater(result['jensen'], 0.)
        self.assertLess(result['log_geometric_gap'], result['log_arithmetic_premium'])

    def test_covariance_components_and_scale_invariance(self):
        b = np.array([-.03, .01, .02, .04])
        m = np.array([.01, -.01, .02, .02])
        model_b = np.array([.006, .0, .01, .014])
        innovation = np.array([-.04, .02, -.01, .08])
        result = spread.moments(b, m+innovation, m, model_b)
        changed = spread.moments(b, m+3.*innovation, m, model_b)
        parts = (m-model_b, model_b-b, innovation)
        for key, series in zip(spread.COMPONENTS, parts, strict=True):
            self.assertAlmostEqual(result['mean_components'][key], series.mean())
            self.assertAlmostEqual(result['covariance'][key], 1.e4*np.cov(b, series, bias=True)[0, 1])
        self.assertAlmostEqual(result['realization_correlation'], changed['realization_correlation'])
        self.assertAlmostEqual(3.*result['covariance']['realization'], changed['covariance']['realization'])

    def test_shared_reference_exact_against_calendar_enumeration(self):
        digits = np.arange(8, dtype=float)-3.5
        first = np.tile(digits, 8)
        second = (2.*digits[:, None]+digits[None, :]).ravel()
        basis = np.array([-.2, .1])
        ending = np.array([10, 11])
        scores = [1.e4*np.mean((basis-basis.mean())*[first[a*8+b], second[b*8+c]])
                  for a, b, c in product(range(8), repeat=3)]
        self.assertAlmostEqual(np.mean(scores), 0.)
        self.assertAlmostEqual(spread.exact_sd(basis, [first, second], ending), np.std(scores))
        independent_sd = 1.e4*np.std(first)*np.sqrt(5.)*.15/2.
        self.assertLess(spread.exact_sd(basis, [first, second], ending), independent_sd)

    def test_terminal_translation_uses_no_imputation(self):
        private = [dict(real_log_growth=.005*d, log_growth=.011,
                        delivery_shift=(.008-.001*d) if d < 13 else None,
                        scored_prior=d not in (0, 4)) for d in range(22)]
        result = spread.terminal_summary(private)
        self.assertEqual(result['proxy_coverage'], 13)
        self.assertEqual(result['both_scored'], 11)
        self.assertEqual(result['official'], 0)
        self.assertEqual(sum(result['compare_abs']), 13)
        self.assertAlmostEqual(result['shift_mean'], np.mean([r['delivery_shift'] for r in private[:13]]))
        self.assertAlmostEqual(result['proxy']['rmse']**2-result['spot']['rmse']**2,
                               sum(result['mse_change_components']))


if __name__ == '__main__':
    unittest.main()
