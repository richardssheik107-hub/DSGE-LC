from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_exposure_price as price
from tests.test_lc_dispatch_settlement_rows import example


def fixture():
    data = {arm: [] for arm in price.ARMS}
    truth = np.zeros((22, 4))
    truth[:11, 2] = .05
    truth[11:, 2] = -.05
    truth[:, 3] = np.linspace(-.025, .020, 22)
    for arm, blocks in data.items():
        for i, day in enumerate(price.DAYS):
            n = 512 if day == '2026-03' else 64
            spot = np.linspace(1.5, 2.5, n)
            outlook = .015 + .001*i + (.3 if n == 512 else 0.)
            logbasis = outlook - (.005 if arm == 'D' else .007)
            means, future = spot*np.exp(outlook), spot*np.exp(logbasis)
            inv = np.linspace(-.08, .04, n)
            block = dict(P=spot, F=future, mean=means, variance=(.03*spot)**2,
                         premium=means-future, growth=means-spot, spread=future-spot,
                         logbasis=np.log(future/spot), outlook=np.log(means/spot), premium_log=np.log(means/future),
                         inventory=inv, free_change=inv+.01, gate=np.ones(n), orders=np.full(n, .7),
                         expected=means, gap=means-future)
            for k, owner in enumerate(price.settlement.AGENTS):
                bound = int(arm == 'D' and k < 2)
                level = future - .001*(k < 2)*spot
                risk = means - level
                block.update({f'value_{owner}': level, f'risk_{owner}': risk,
                              f'limit_{owner}': level-future, f'bound_{owner}': np.full(n, bound),
                              f'side_{owner}': np.full(n, (-1)**k*bound), f'mass_{owner}': np.full(n, .9),
                              f'cov_{owner}': -.9*risk})
            blocks.append(block)
    return data, truth


class ExposurePriceTests(unittest.TestCase):
    def test_extract_uses_installed_volume_for_same_pricing_addresses(self):
        args, _ = example(1, None)
        t, x, v, j, _ = args
        allocate, limit = t.allocation, t.volume

        def with_positions(state, controls):
            z = allocate(state, controls)
            # A zero valuation gap makes either position eligible at a fixed quote.
            z['h'][:] = [limit, -limit, 0.]
            return z

        t.allocation = with_positions
        first = price.extract(t, x, v, j)
        t.volume = 2.*limit
        wider = price.extract(t, x, v, j)
        np.testing.assert_array_equal(first['bound_I'], 1)
        np.testing.assert_array_equal(first['bound_D'], 1)
        np.testing.assert_array_equal(wider['bound_I'], 0)
        np.testing.assert_array_equal(wider['bound_D'], 0)
        np.testing.assert_array_equal(wider['bound_F'], 0)
        np.testing.assert_array_equal(first['logbasis'], wider['logbasis'])
        np.testing.assert_array_equal(first['premium_log'], wider['premium_log'])
        self.assertEqual(t.volume, 2.*limit)

    def test_summary_preserves_equal_month_weights_and_710_shape(self):
        data, truth = fixture()
        result = price.summary(data, truth)
        self.assertEqual(set(result), {'D', 'candidate', 'zero'})
        raw = np.array([month['logbasis'].mean() for month in data['D']])
        for key, window in [('all', slice(None)), ('build', slice(11)), ('other', slice(11, None))]:
            ref = raw[window]
            actual = truth[window, 3]
            score = result['D'][key]['score']
            self.assertAlmostEqual(result['D'][key]['means']['logbasis'], ref.mean())
            self.assertAlmostEqual(score['rmse'], np.sqrt(np.mean((ref-actual)**2)))
            self.assertAlmostEqual(result['zero'][key]['rmse'], np.sqrt(np.mean(actual**2)))
            self.assertAlmostEqual(result['candidate'][key]['shift']['logbasis'], -.002)
            self.assertEqual(result['D'][key]['means']['bound_I'], 1.)
            self.assertEqual(result['candidate'][key]['means']['bound_I'], 0.)
        self.assertNotAlmostEqual(result['D']['all']['means']['logbasis'],
                                  np.concatenate([z['logbasis'] for z in data['D']]).mean())
        monthly = [price.settlement.decompose(z) for z in data['D']]
        arrays = {key: np.array([row[key] for row in monthly]) for key in monthly[0]}
        old = price.settlement.panel(arrays, truth[:, 3], np.arange(22))
        self.assertEqual(result['D']['all']['means'], old['means'])

    def test_check_rejects_corrupt_public_aggregates_and_incomplete_branch_input(self):
        data, truth = fixture()
        output = price.summary(data, truth)
        for key in ('bound_F', 'risk_I'):
            corrupt = deepcopy(output)
            corrupt['candidate']['all']['means'][key] += 2.
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                price.check(corrupt)
        output['zero']['all']['rmse'] += .01
        with self.assertRaises(AssertionError):
            price.check(output)
        data['candidate'][0]['P'] = data['candidate'][0]['P'][:-1]
        with self.assertRaises(ValueError):
            price.summary(data, truth)


if __name__ == '__main__':
    unittest.main()
