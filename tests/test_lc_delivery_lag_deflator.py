"""#590. Synthetic prices, prior quotes, exposure masks and release boundaries."""
from copy import deepcopy
from math import log
import unittest

import numpy as np

from scripts.lc_evidence import delivery_lag_deflator as d


def rows():
    return [
        dict(month='2024-12', day='2024-12-13', rank='10', spot=10., close=11.,
             cpi=1., basis=log(1.1), contract='LC2501'),
        dict(month='2025-01', day='2025-01-16', rank='10', spot=12., cpi=1.5,
             dp=log(.8), dp_nominal=log(1.2)),
    ]


def sample(n):
    x = (np.arange(n) - (n-1)/2.) / n
    zero = np.zeros_like(x)
    obs = np.column_stack((zero, -x, x, zero))
    model = np.column_stack((3*x, x, -x, x))
    prices = np.column_stack((-x, x, zero))
    return obs, model, prices


class Deflator(unittest.TestCase):
    def test_non_scored_predecessor(self):
        table = rows()
        np.testing.assert_allclose(d.quotes(table, ['2025-01']), [[log(.8), log(1.2), log(1.1)]])
        for i, k, bad in [(0, 'month', '2024-11'), (0, 'contract', 'LC2502'),
                          (1, 'day', '2024-12-31'), (1, 'rank', '9'),
                          (0, 'basis', -log(1.1)), (0, 'spot', 0.), (1, 'cpi', 1.),
                          (1, 'dp', log(1.2)), (1, 'dp_nominal', log(.8))]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                table = rows()
                table[i][k] = bad
                d.quotes(table, ['2025-01'])

    def test_changes_only_the_outcome(self):
        obs, model, prices = sample(6)
        frozen = model.copy()
        row = d.compare(obs, model, prices)
        d.check_window(row, 6)
        self.assertEqual(row['real'], dict(observed_covariance='negative', cross='negative',
                                           gain='negative', basis_plan='positive'))
        self.assertEqual(row['nominal'], dict(observed_covariance='positive', cross='positive',
                                              gain='positive', basis_plan='positive'))
        np.testing.assert_array_equal(model, frozen)
        row['nominal']['basis_plan'] = 'negative'
        with self.assertRaises(ValueError):
            d.check_window(row, 6)

    def test_prior_quote_and_real_price_are_fixed(self):
        obs, model, prices = sample(7)
        prices[:, 1] = prices[:, 0]
        row = d.compare(obs, model, prices)
        self.assertEqual(row['real'], row['nominal'])
        for col in (0, 2):
            wrong = prices.copy()
            wrong[0, col] += .05
            with self.assertRaises(ValueError):
                d.compare(obs, model, wrong)
        with self.assertRaises(ValueError):
            d.compare(obs[:5], model[:5], prices[:5])

    def test_same_counts_can_hide_opposite_flips(self):
        obs, model, prices = sample(6)
        one = d.compare(obs, model, prices)
        obs[:, 1] *= -1
        prices[:, :2] *= -1
        two = d.compare(obs, model, prices)
        result = d.aggregate([one, two])
        d.check_group(result, 2)
        self.assertEqual(result['real'], result['nominal'])
        self.assertEqual(result['changed'], dict(observed_covariance=2, cross=2, gain=2, basis_plan=0))
        bad = deepcopy(result)
        bad['changed']['basis_plan'] = 1
        with self.assertRaises(ValueError):
            d.check_group(bad, 2)
        bad = deepcopy(result)
        bad['changed']['gain'] = 3
        with self.assertRaises(ValueError):
            d.check_group(bad, 2)

    def test_same_masks_as_586(self):
        obs, model, prices = sample(22)
        data = dict(observed=obs, **{'544': model, '571': -model})
        omitted = ~np.eye(22, dtype=bool)
        masks = dict(target=list(omitted), before_quote=[np.arange(22)<6],
                     announcement=list(omitted[1:] & omitted[:-1]))
        ref = d.prior.evaluate(data, masks)
        result = d.evaluate(data, prices, masks)
        d.diagnosis.lag.validate_counts(result)
        for arm, table in result.items():
            for key, n in d.WINDOWS.items():
                d.check_window(table[key], n)
                self.assertEqual(table[key]['real']['gain'], ref[arm][key]['residuals']['relative']['gain'])
            for key, n in d.CUTS.items():
                d.check_group(table[key], n)
                self.assertEqual(table[key]['real']['basis_plan'], ref[arm][key]['swaps']['basis_plan'])
                self.assertEqual(table[key]['changed']['observed_covariance'], n)

    def test_external_only(self):
        with self.assertRaises(ValueError):
            d.release(d.ROOT)
