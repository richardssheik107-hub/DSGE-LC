"""Portable checks of the #788 original three-owner pricing inputs."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_kernel_inputs as kernel


def market():
    p = SimpleNamespace(beta=.98, gamma=(1., 1., 2., 3.))
    prices = np.array([np.linspace(1., 3., 8), np.linspace(2., 3., 8)])
    consumption = np.stack((np.ones_like(prices), 1.+prices, 5.-prices,
                            np.ones_like(prices)*1.2), axis=2)
    current = dict(spot=np.full(2, 2.), forward=prices.mean(1),
                   consumption=np.array([[1., .8, .6, .9], [1.2, .4, .6, 1.]]),
                   h=np.tile([-.3, .3, 0.], (2, 1)))
    future = dict(spot=np.repeat(prices.ravel(), 2),
                  consumption=np.repeat(consumption.reshape(-1, 4), 2, axis=0))
    model = SimpleNamespace(volume=.3, unit=.5, m=SimpleNamespace(c0=SimpleNamespace(spot=2., q=.4)))
    return p, current, future, model, prices, consumption


class KernelInputsTest(unittest.TestCase):
    def test_each_owner_keeps_its_own_positive_normalized_kernel(self):
        p, current, future, model, prices, consumption = market()
        values, weights, raw = kernel._normalized(p, current, future)
        reference = p.beta/8.*(current['consumption'][:, None, 1:]/consumption[:, :, 1:])**np.array(p.gamma[1:])
        assert_allclose(raw, reference, atol=1.e-14, rtol=0.)
        assert_allclose(weights, reference/reference.sum(1, keepdims=True), atol=1.e-14, rtol=0.)
        assert_allclose(values, (prices[:, :, None]*weights).sum(1), atol=1.e-14, rtol=0.)
        self.assertFalse(np.allclose(weights[:, :, 0], weights[:, :, 1]))
        self.assertTrue((kernel._positions(model, current, values)[0] > 0.).all())

    def test_bad_lower_collateral_twin_price_or_consumption_is_rejected(self):
        for key, item in (('spot', 0), ('consumption', (0, 2))):
            p, current, future, _, _, _ = market()
            future[key][item] += .01
            with self.subTest(key=key), self.assertRaises(ValueError):
                kernel._normalized(p, current, future)

    def test_interior_financial_valuation_and_limit_positions_are_required(self):
        p, current, future, model, _, _ = market()
        values, _, _ = kernel._normalized(p, current, future)
        wrong_value = values.copy()
        wrong_value[0, 2] += .01
        with self.assertRaises(ValueError):
            kernel._positions(model, current, wrong_value)
        current['h'][0] = [-.29, .28, .01]
        with self.assertRaises(ValueError):
            kernel._positions(model, current, values)

    def test_tighter_collateral_twin_is_also_checked(self):
        future = dict(collateral=np.array([.1, .2]), bond_price=np.ones(2), spot=np.ones(2),
                      next_bonds=np.tile([-.08, 0., 0., .08], (2, 1)),
                      h=np.tile([-.5, 0., .5], (2, 1)))
        with self.assertRaisesRegex(ValueError, 'slack'):
            kernel._collateral(future)
        future['next_bonds'][:, 3] = .15
        kernel._collateral(future)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            kernel._collateral(dict(future, collateral=future['collateral'][::-1]))


if __name__ == '__main__':
    unittest.main()
