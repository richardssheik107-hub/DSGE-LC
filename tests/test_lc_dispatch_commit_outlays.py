"""#797. Synthetic conditional outlays, with a separate scalar price-index solve."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from scripts.lc_evidence.dispatch_commit_outlays import replay


def fixture():
    r = dict(alpha_n=.43, alpha_s=.19, alpha_c=.16, a0=1.13, al=1.25, A=1.8,
             epsilon=2.2, chi=1., eta=1., gamma=np.ones(4), costs_proved=1.,
             flex_k=.7, flex_star=.52, cell_b=2., mu=1., r0=1., cell_slopes=np.full(3, 2.),
             parent_Q=1.24, share=.46, loss=.91, storage_linear=.025, storage_quadratic=.8,
             k_stock=.5, adjustment_q=.56, k_plan=.47, u=2., xi=.22, theta=.18)
    for suffix, index in (('1', np.arange(8)), ('2', np.arange(8, 72).reshape(8, 8))):
        t = index / 100.
        for key, start in dict(omega=.24, picked=.35, cj=.03, ac=.02, advance_custody=.007,
                               held_bill=.001, material=.4, toll=.12, q_point=.23).items():
            r[key+suffix] = start*(1.+t)
        r['cons'+suffix] = (1.+t[..., None])*np.array([22., .23, .11, .03])
        r['free_prev'+suffix] = .21+t
    return (r, 5, np.linspace(.8, 1.4, 9), np.linspace(.2, .84, 9),
            np.linspace(1., 1.25, 9), np.linspace(.43, .11, 9), np.array([1.04, .81]))


class TestOutlays(unittest.TestCase):
    def test_scalar_replay(self):
        r, s, Q, f, P, I, H = fixture()
        result = replay(r, s, Q, f, P, I, H)
        self.assertEqual(set(result), {'wage', 'output', 'worker', 'net', 'tight', 'anchored'})
        for i in range(9):
            def node(key):
                return r[key+'2'][s, i-1] if i else r[key+'1'][s]

            excess = max(0., f[i]-.52)
            sales = (P[i]+.7*excess)*f[i]/.19
            omega = node('omega')

            def volume(w):
                return 1.8*(.43*sales/w)**.43 * f[i]**.19 * node('picked')**.16

            def index(w):
                return (1.-omega)*(w/1.13)**(-1.2)+omega*(sales/volume(w))**(-1.2)-1.

            w = brentq(index, 1.e-6, 1.e3, xtol=1.e-14)
            y = volume(w)*(sales/volume(w))**2.2/omega
            labor = .43*sales/w + (1.-omega)*(w/1.13)**(-2.2)*y/1.13 + Q[i]/1.25
            # All four cell slopes equal two, so the tangent is analytic.
            m = node('material') + np.sqrt(4./3.) - 1. - 1.e-12
            base = sum(node(key) for key in ('cj', 'ac', 'advance_custody', 'held_bill'))
            net = y - w/labor - Q[i]*m - base - .35*excess**2
            iq = Q[0] if i else 1.24
            ii = I[0] if i else node('free_prev')
            U = 2.*max(.46*(node('q_point')+f[i])-.91*ii, 0.)
            cost = (.28*(Q[i]-iq)**2 + .235*(Q[i]-H[int(i > 0)])**2
                    + .025*I[i] + .4*I[i]**2 + .25*(I[i]-ii)**2
                    + U**2/4. + .11*(node('toll')-.18*Q[i])**2)
            expected = [w, y, w/labor, net, net-cost, net-cost-sum(node('cons')[1:])]
            assert_allclose([result[k][i] for k in ('wage', 'output', 'worker', 'net',
                                                    'tight', 'anchored')],
                            expected, rtol=2.e-12, atol=2.e-12)

    def test_common_inherited_state_and_plans(self):
        r, s, Q, f, P, I, H = fixture()
        before = replay(r, s, Q, f, P, I, H)
        for vector, indices in ((Q, slice(1, 9)), (I, slice(1, 9)), (H, slice(0, 1))):
            vector[0] += .08
            after = replay(r, s, Q, f, P, I, H)
            vector[0] -= .08
            assert_allclose(after['net'][indices], before['net'][indices])
            self.assertTrue(np.all(np.abs(after['tight'][indices]-before['tight'][indices]) > 1.e-8))
            if vector is H:
                assert_allclose(after['tight'][1:], before['tight'][1:])
        H[1] += .05
        after = replay(r, s, Q, f, P, I, H)
        assert_allclose(after['tight'][0], before['tight'][0])
        assert_allclose(after['tight'][1:]-before['tight'][1:],
                        .235*((Q[1:]-.81)**2 - (Q[1:]-.86)**2), atol=1.e-14)

    def test_small_receipts_and_price_changes(self):
        r, s, Q, f, P, I, H = fixture()
        f[1] = 1.e-9
        run = replay(r, s, Q, f, P, I, H)
        P[1] *= 1.04
        changed = replay(r, s, Q, f, P, I, H)
        self.assertTrue(changed['output'][1] > run['output'][1] > 0.)
        for k in run:
            keep = np.arange(9) != 1
            assert_allclose(changed[k][keep], run[k][keep])

    def test_domain(self):
        r, s, Q, f, P, I, H = fixture()
        for bad in ((9, Q, f, P, I, H), (s, Q, f, P, I, Q), (s, Q, f*0., P, I, H),
                    (s, Q, f, P, I[:-1], H), (s, Q, f, P*np.nan, I, H)):
            with self.assertRaises(ValueError):
                replay(r, *bad)


if __name__ == '__main__':
    unittest.main()
