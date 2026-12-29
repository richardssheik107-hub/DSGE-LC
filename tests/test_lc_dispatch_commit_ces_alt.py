"""Independent analytic fixtures for the CES resource replay."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_commit_ces_alt as alt


def example():
    branch = np.linspace(0., 1., 72)
    return dict(n=.5, h=1.3, s=.22, al=1.4, k=.6, star=.4,
                t0=np.log(.65+.16*branch), resource=np.log(.2+.4*branch),
                per=.21+.52*branch, base=.03+.08*branch, lo=.05+.07*branch,
                hi=1.+.13*branch, P=np.full(72, np.nan), pressure=np.full(72, 99.))


def expected(p, f, revenue, ratio_excess):
    w = np.exp(p['t0'])*((1.+ratio_excess)/ratio_excess)**(1./p['h'])
    other_labor = revenue*(p['n']+ratio_excess)/w
    q_best = p['al']*(np.sqrt(w/(p['al']*p['per']))-other_labor)
    Q = np.clip(q_best, p['lo'], p['hi'])
    fees = .5*p['k']*np.maximum(f-p['star'], 0.)**2
    return revenue*(1.+ratio_excess)-w/(other_labor+Q/p['al'])-p['per']*Q-p['base']-fees


class CommitCesAlt(unittest.TestCase):
    def test_quadratic_ces_ratio_identity(self):
        p = example()
        P = np.linspace(.12, .92, 216).reshape(3, 72)
        f = np.linspace(.14, .77, 216).reshape(3, 72)
        revenue = (P+p['k']*np.maximum(f-p['star'], 0.))*f/p['s']
        z = (np.exp(p['n']*p['t0']-p['resource'])*revenue**.5/f**p['s'])**p['h']
        # For n=1/2 the defining equation is t*(1+t)=z**2.
        t = 2.*z**2/(1.+np.sqrt(1.+4.*z**2))
        actual = alt.net(p, P, f)
        self.assertEqual(actual.shape, (3, 72))
        np.testing.assert_allclose(actual, expected(p, f, revenue, t), atol=1e-10, rtol=0.)

    def test_general_share_and_three_production_regimes(self):
        p = example()
        p['n'], p['h'], p['k'] = .37, .82, 0.
        P = np.linspace(.34, .61, 72)[None, :]
        f = np.linspace(.17, .33, 72)[None, :]
        t = np.geomspace(.18, 3., 72)
        revenue = P*f/p['s']
        # Prescribe the CES B-good index share 1/(1+t) and recover its scale.
        log_odds = p['n']*np.log(t)+(1.-p['n'])*np.log1p(t)
        p['resource'] = (
            p['n']*p['t0']+(1.-p['n'])*np.log(revenue[0])-p['s']*np.log(f[0])
            -log_odds/p['h']
        )
        w = np.exp(p['t0'])*((1.+t)/t)**(1./p['h'])
        N = (revenue*(p['n']+t)/w)[0]
        planned = np.tile([.05, .5, 1.2], 24)
        p.update(lo=np.full(72, .2), hi=np.full(72, .8),
                 per=w/(p['al']*(N+planned/p['al'])**2))
        best = np.tile([.2, .5, .8], 24)
        target = revenue*(1.+t)-w/(N+best/p['al'])-p['per']*best-p['base']
        np.testing.assert_allclose(alt.net(p, P, f), target, atol=1e-10, rtol=0.)

    def test_fixed_production_and_receiving_kink(self):
        p = example()
        p['lo'] = p['hi'] = np.linspace(.1, 1., 72)
        P = np.full((3, 72), .52)
        f = np.broadcast_to(np.array([.399999, .4, .400001])[:, None], P.shape)
        v = P+p['k']*np.maximum(f-p['star'], 0.)
        revenue = v*f/p['s']
        z = (np.exp(.5*p['t0']-p['resource'])*np.sqrt(revenue)/f**p['s'])**p['h']
        t = 2.*z**2/(1.+np.sqrt(1.+4.*z**2))
        actual = alt.net(p, P, f)
        np.testing.assert_allclose(actual, expected(p, f, revenue, t), atol=1e-10, rtol=0.)
        self.assertTrue(np.all(np.diff(actual, axis=0) > 0.))

    def test_all_production_bounds_zero(self):
        p = example()
        p['lo'] = p['hi'] = 0.
        P, f = np.full((1, 72), .8), np.full((1, 72), .3)
        revenue = P*f/p['s']
        z = (np.exp(.5*p['t0']-p['resource'])*np.sqrt(revenue)/f**p['s'])**p['h']
        t = 2.*z**2/(1.+np.sqrt(1.+4.*z**2))
        np.testing.assert_allclose(alt.net(p, P, f), expected(p, f, revenue, t),
                                   atol=1e-10, rtol=0.)

    def test_rejects_invalid_domain(self):
        p = example()
        P, f = np.full((1, 72), .2), np.full((1, 72), .4)
        cases = [
            (p, P[0], f[0]), (p, P, f[:, :71]), (p, P, 0.*f),
            (p, P*np.nan, f), (dict(p, h=0.), P, f),
            (dict(p, lo=2., hi=1.), P, f), (dict(p, per=0.), P, f),
        ]
        for inputs in cases:
            with self.subTest(shapes=[np.shape(x) for x in inputs[1:]]):
                with self.assertRaises(ValueError):
                    alt.net(*inputs)


if __name__ == '__main__':
    unittest.main()
