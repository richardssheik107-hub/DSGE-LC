"""Synthetic spot-price identities against the registered production conditions."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import (dispatch_advance_problem as advance, dispatch_defer_problem as defer,
                                dispatch_model, dispatch_revoke_problem as revoke,
                                dispatch_spot_terms as spot)
from tests.test_lc_dispatch_defer_problem import factory, original_four


def numeric_case():
    p = SimpleNamespace(al=2., beta=.5, gamma=(1., 2., 3., 1.), m_bar=.5,
                        alpha_q=2., nu_q=2., ramp_weights=(.5, .25), adjustment_q=.4)
    m = SimpleNamespace(p=p, theta=.25, xi=.8, share=.5, k=.3)
    x = np.zeros((2, 27))
    x[:, 1] = np.log([2., 4.])
    x[:, 4] = [1., 7.]
    x[:, 6] = [1.5, 3.5]
    x[:, 9] = 1.
    x[:, 17] = [2., 7.]
    current = np.ones((2, 4))
    current[:, 1] = [2., 4.]
    z = dict(spot=np.array([7.9, 7.75]), q=np.array([3., 6.]), w=np.array([2., 4.]),
             toll=np.array([.5, 2.]), U=np.array([.2, .4]), delta_MC=np.array([.5, -.5]),
             consumption=current)
    future = np.ones((16, 4))
    future[:, 1] = np.r_[np.tile([1., 4.], 4), np.tile([2., 8.], 4)]
    future[:, 2] = np.arange(1., 17.)
    next_q = np.r_[np.tile([4., 1.], 4), np.tile([5., 8.], 4)]
    return m, x, z, dict(q=next_q, consumption=future)


class SpotTermsTests(unittest.TestCase):
    def test_each_term_and_discount_in_price_units(self):
        result = spot.terms(*numeric_case())
        expected = [[1., 2.], [1., 2.], [5., 4.], [.05, -.1],
                    [.1, .2], [.3, -.3], [.8, -.4], [-.35, .35]]
        self.assertEqual(tuple(result), spot.NAMES)
        assert_allclose(list(result.values()), expected, atol=1.e-14, rtol=0.)

    def test_rejects_quote_gap_and_incomplete_successors(self):
        m, x, z, f = numeric_case()
        with self.assertRaisesRegex(ValueError, 'identity'):
            spot.terms(m, x, dict(z, spot=z['spot']+.01), f)
        with self.assertRaisesRegex(ValueError, 'future production'):
            spot.terms(m, x, z, dict(f, q=f['q'].reshape(2, 8)))
        bad = f['consumption'].copy()
        bad[3, 1] = 0.
        with self.assertRaisesRegex(ValueError, 'Positive producer'):
            spot.terms(m, x, z, dict(f, consumption=bad))

    def check_row(self, model, x, z, f):
        n = len(x)
        raw = model.equations(x, z, f, False)[:, 3]
        scaled = model.equations(x, z, f, True)[:, 3]
        assert_allclose(raw, model.m.c0.spot*scaled, rtol=0., atol=1.e-12)
        self.assertGreater(np.max(np.abs(raw)), 1.e-8)
        with self.assertRaisesRegex(ValueError, 'identity'):
            spot.terms(model.m, x[:, :27], z, f)
        # The oracle supplies the unbalanced raw row on unsolved test controls.
        # Hold all its other inputs fixed to verify the production equation alone.
        balanced = dict(z, spot=z['spot']-raw)
        terms = spot.terms(model.m, x[:, :27], balanced, f)
        self.assertTrue(all(a.shape == (n,) for a in terms.values()))
        assert_allclose(sum(terms.values()), balanced['spot'], atol=1.e-12, rtol=0.)

    def test_actual_row_for_original_surprise_announced_and_revoked(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = original_four(t)
            self.check_row(t, x[1], t.allocation(x[1], v[1]), t.allocation(x[2], v[2]))

            late = defer.Forest(t, x, v, 1)
            surprise = [a.copy() for a in late.seed]
            surprise[0][:, 32] = .01
            sx, sv = late.init(3, surprise)
            self.check_row(late, sx[0], late.allocation(sx[0], sv[0]), late.allocation(sx[1], sv[1]))

            announced = object.__new__(advance.Advance)
            announced.inner, announced.m, announced.j, announced.start = t, t.m, 1, x[0].copy()
            V = [a.copy() for a in v]
            V[0][:, 0] += .002
            V[1] = np.column_stack((V[1], np.linspace(.01, 1., 8)))
            X, V = announced.init(4, V)
            allocation = [announced.allocation(a, b) for a, b in zip(X, V, strict=True)]
            self.assertGreater(allocation[1]['defer'].min(), 0.)
            self.assertGreater(allocation[1]['mu_upper'].max(), 0.)
            for j in (0, 1, 2):
                self.check_row(announced, X[j], allocation[j], allocation[j+1])

            lower = X[1].copy()
            lower[:, 3] -= .01
            withdrawn = revoke.Revoke(t, X, V, 1, lower)
            rx, rv = withdrawn.init(3, withdrawn.seed)
            self.assertFalse(np.array_equal(rx[0], x[1]))
            self.check_row(withdrawn, rx[0], withdrawn.allocation(rx[0], rv[0]),
                           withdrawn.allocation(rx[1], rv[1]))


if __name__ == '__main__':
    unittest.main()
