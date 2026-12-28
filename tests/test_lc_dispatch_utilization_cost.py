"""Synthetic #711 processing costs with three lines and unequal future weights."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_utilization_cost as cost


def sample():
    a = np.array([[1.2, .8, 1.1], [.9, .95, 1.05]])
    own = np.array([.3, .15, .22])
    ded = np.array([.12, .13, .08])
    K, slope = np.array([1.5, 1.4]), np.array([.9, 1.7, 1.3])
    u, r0, mu, b = .88, .72, .54, 2.
    q = a*own*np.array([u, .67, .44])
    toll = a*ded*np.array([.65, u, .52])
    lam = np.broadcast_to([.07, -.0002, 0.], a.shape).copy()
    psi = np.broadcast_to([0., .051, -.0001], a.shape).copy()
    prev = a*np.array([1.05, .98, 1.01])
    star = a*np.array([1.03, 1.08, .93])
    target = q*np.array([.98, 1.02, .94])
    eta, scale, chi = 3.25, .37, .51
    future = a[:, None, :]*np.array([[1.01, 1.02, .94], [.96, 1.04, 1.06]])
    next_K = np.array([[1.45, 1.55], [1.39, 1.48]])
    disc = np.array([[.88, 1.04], [1.05, .95]])
    future0 = (disc/next_K).mean(1)
    future1 = ((disc/next_K)[:, :, None]*future).mean(1)

    def derivative(v, share, s):
        fixed = .5*s*r0**2-mu*r0*b/(1.+b)
        return share*fixed-.5*s*(v/a)**2/share

    ts = mu*b/r0
    margin = derivative(q, own, slope)+derivative(toll, ded, ts)-u*(own*lam+ded*psi)
    entry = margin/(own+ded)+scale*(a/K[:, None])**(eta-1.)+chi*(a-prev)/K[:, None]
    y = dict(q=q, target=target, toll=toll, a=a, prev_a=prev, K=K,
             own_share=own, ded=ded, weight=own+ded, slope=slope, toll_slope=ts,
             u=u, scale=scale, eta=eta, chi=chi, future0=future0, future1=future1,
             lambda_own=lam, lambda_toll=psi, r0=r0, mu=mu, b=b, entry=entry)
    return y, star, (future, next_K, disc)


def direct(y, star, future, next_K, disc):
    """Evaluate the expanded perspective and both full future squares."""
    r, mu, b = y['r0'], y['mu'], y['b']
    a, q, own = y['a'], y['q'], y['own_share']

    def cell(volume, cap, s):
        return ((.5*s*r*r-mu*r*b/(1.+b))*cap+(mu-s*r)*volume+.5*s*volume**2/cap)

    def bill(v, active):
        K = y['K'][:, None]
        op = y['scale']*active**y['eta']*K**(1.-y['eta'])/y['eta']
        later = ((disc/next_K)[:, :, None]*(future-active[:, None, :])**2).mean(1)
        adj = .5*y['chi']*((active-y['prev_a'])**2/K+later)
        return (cell(v, active*own, y['slope'])+cell(y['toll'], active*y['ded'], y['toll_slope'])
                +y['weight']*(op+adj)+1.7*v)

    tangent = mu+y['slope']*(q/(a*own)-r)+y['lambda_own']+1.7
    return bill(y['target'], star)-bill(q, a)-tangent*(y['target']-q)


class UtilizationCost(TestCase):
    def test_full_future_levels_and_signed_rents(self):
        y, star, future = sample()
        result = cost.parts(y, star)
        self.assertEqual(tuple(result), ('own', 'toll', 'operating', 'current', 'future',
                                        'rents', 'residual', 'total'))
        np.testing.assert_allclose(result['total'], direct(y, star, *future), atol=1.e-14)
        for k in ('own', 'toll', 'operating', 'current', 'future'):
            self.assertTrue((result[k] > 0.).all())
        change = star-y['a']
        rents = (y['lambda_own']*((y['u']*star*y['own_share']-y['target'])
                                  -(y['u']*y['a']*y['own_share']-y['q']))
                 +y['lambda_toll']*y['u']*change*y['ded'])
        np.testing.assert_allclose(result['rents'], rents, atol=1.e-15)
        self.assertTrue((abs(result['residual']) > 1.e-5).any())
        np.testing.assert_allclose(result['future'], result['current']*(
            y['K']*y['future0'])[:, None], atol=1.e-15)

    def test_fixed_activation_and_exact_nesting(self):
        y, _, _ = sample()
        result = cost.parts(y, y['a'])
        for k in ('toll', 'operating', 'current', 'future', 'residual'):
            np.testing.assert_array_equal(result[k], 0.)
        np.testing.assert_allclose(result['rents'], y['lambda_own']*(y['q']-y['target']))
        self.assertTrue((result['rents'][:, 1] > 0.).all())
        for term in cost.parts(dict(y, target=y['q']), y['a']).values():
            np.testing.assert_array_equal(term, np.zeros_like(y['a']))

    def test_constant_own_rate_and_small_operating_curvature(self):
        y, star, _ = sample()
        y['target'] = y['q']*star/y['a']
        self.assertLess(cost.parts(y, star)['own'].max(), 1.e-30)
        y['future1'] = y['entry']/y['chi']+y['a']*y['future0'][:, None]
        tiny = y['a']*(1.+1.e-10)
        result = cost.parts(y, tiny)
        np.testing.assert_allclose(result['residual'], 0., atol=1.e-25)
        K = y['K'][:, None]
        curvature = y['weight']*y['scale']*(y['eta']-1.)*(y['a']/K)**(y['eta']-2.)/K
        np.testing.assert_allclose(result['operating'], .5*curvature*(tiny-y['a'])**2,
                                   atol=0., rtol=1.e-9)

    def test_bad_entry_and_shapes(self):
        y, star, _ = sample()
        for changes in (dict(entry=y['entry']+.01), dict(future0=np.ones(3)),
                        dict(weight=y['own_share']), dict(toll_slope=1.),
                        dict(lambda_toll=np.full((2, 3), np.nan))):
            with self.assertRaises(ValueError):
                cost.parts(dict(y, **changes), star)
        with self.assertRaises(ValueError):
            cost.parts(y, np.zeros_like(star))
