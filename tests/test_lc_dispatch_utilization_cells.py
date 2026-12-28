"""#711 tests at synthetic controls satisfying the three activity equations."""
from contextlib import contextmanager
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_model, dispatch_utilization_cells as src
from tests.test_lc_dispatch_defer_problem import factory, original_four


@contextmanager
def sample(j):
    t = factory()
    t.ix = 1
    with dispatch_model.installed(t, 'both'):
        m, p = t.m, t.m.p
        x, v = original_four(t)
        v[j][:, 26] = -1.e-12
        z = t.allocation(x[j], v[j])
        x[j+1] = t.move(x[j], z).reshape(-1, 27)
        # Make next activation changes exactly price the current activities.
        # No other equation is assumed to have been solved in this fixture.
        v[j+1][:, 8] += np.tile(np.linspace(-.01, .01, 8), 8**j)
        f = t.allocation(x[j+1], v[j+1])
        M = p.beta*(np.repeat(z['consumption'][:, 1], 8)/f['consumption'][:, 1])**p.gamma[1]
        K = x[j+1][:, 6]+x[j+1][:, 9:11]@p.ramp_weights
        for i, key in enumerate(src.ROUTES):
            a = x[j+1][:, 20+i]+np.repeat(z['entry_'+key], 8)*K/(m.chi*M)
            v[j+1][:, 19+i] = np.log(a/m.positive_anchor[19+i])
        for i in range(j+1, 4):
            x[i+1] = t.move(x[i], t.allocation(x[i], v[i])).reshape(-1, 27)
        yield t, x, v, M, K


class UtilizationTests(unittest.TestCase):
    def test_dated_target_and_signed_shadow_values(self):
        growth = np.array([.004, -.002, .003])
        for j in (1, 2):
            with self.subTest(j=j), sample(j) as (t, x, v, M, K):
                r = src.cells(t, x, v, j, growth)
                self.assertEqual(tuple(r), src.FIELDS)
                self.assertTrue(all(a.shape == (8**j, 3) for a in r.values()))
                prev = t.allocation(x[j-1], v[j-1])
                totals = np.column_stack([prev['q_'+k] for k in src.ROUTES])
                assert_allclose(r['target']+r['toll'], np.repeat(totals, 8, 0)*np.exp(growth))
                assert_allclose(r['prev_q'][:, 2], np.repeat(prev['q'], 8))
                assert_array_equal(r['prev_a'], x[j][:, 20:23])
                self.assertTrue(np.all(r['lambda_own'][:, 0] < 0.))
                assert_allclose(r['future0'][:, 0], (M/K).reshape(-1, 8).mean(1))
                active = t.m.positive_anchor[19:22]*np.exp(v[j+1][:, 19:22])
                assert_allclose(r['future1'], (active*(M/K)[:, None]).reshape(-1, 8, 3).mean(1))
                assert_allclose(r['entry'], r['chi']*(r['future1']-r['future0']*r['a']),
                                atol=1.e-13, rtol=0.)
                self.assertTrue(np.all(r['batch_ok'] == 1))
                self.assertTrue(np.all(r['tail_ok'] <= r['batch_ok']))

    def test_keep_unsupported_rows_and_distinguish_later_inventory(self):
        with sample(1) as (t, x, v, _, _):
            for g in ([-2., 0., 0.], [.9, 0., 0.]):
                r = src.cells(t, x, v, 1, np.array(g))
                assert_array_equal(r['batch_ok'], np.zeros((8, 3)))
                assert_array_equal(r['tail_ok'], r['batch_ok'])
            r = src.cells(t, x, v, 1, np.full(3, -.07))
            self.assertTrue(np.all(r['batch_ok'] == 1))
            self.assertTrue(np.all(r['tail_ok'] == 0))

    def test_original_activities_and_foc_must_be_signed(self):
        with sample(2) as (t, x, v, _, _):
            with self.assertRaises(ValueError):
                src.cells(t, x, v, 2, np.zeros(2))
            x[2][0, 20] += .01
            with self.assertRaisesRegex(ValueError, 'Activity at opening'):
                src.cells(t, x, v, 2, np.zeros(3))
        with sample(1) as (t, x, v, _, _):
            v[2][-1, 8] += .1
            with self.assertRaisesRegex(ValueError, 'Euler'):
                src.cells(t, x, v, 1, np.zeros(3))


if __name__ == '__main__':
    unittest.main()
