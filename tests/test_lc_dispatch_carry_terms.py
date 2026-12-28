"""Synthetic #676 checks, including the kink and both original KKT faces."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_carry_terms as carry


def sample():
    p = SimpleNamespace(inventory_survival=.8, beta=.75, gamma=(3., 1., 2., 3.),
                        storage_linear=.1, storage_quadratic=.25)
    m = SimpleNamespace(p=p, share=.5, u=2., factor=.5, pref=.5, qref=2.,
                        c0=SimpleNamespace(q=2., spot=2.))
    b = dict(q=[2., 4.], spot=[2., 4.], forward=[1., 2.], inv=[.25, 2.],
             plant_stock=[.5, 2.25], held=[.05, .05], client=[.1, .1], earmarked=[.1, .1],
             ds=[1., 1.], picked=[.5, .6], U=[.4, 0.], producer=[1., 1.])
    # First address: positive rush and zero derivative. Second: free stock
    # at zero and derivative +1. Future discounted receipts are 2.88, 1.3575.
    z = dict(q=[2., 1.], spot=[3.055, 3.2575], forward=[3.2, 4.4], inv=[.5, 0.],
             plant_stock=[.9, .4], held=[.15, .15], client=[.125, .125],
             earmarked=[.125, .125], ds=[1., 1.], picked=[.5, 1.4],
             U=[1.05, 0.], producer=[2., 1.])
    f = dict(spot=[4., 2.]*4+[2., 4.]*4, inv=[.3, .5]*4+[.8, 0.]*4,
             producer=[1., 4.]*4+[1., 2.]*4, U=[.8, .2]*4+[0., .1]*4)
    return (m, *({k: np.array(v) for k, v in row.items()} for row in (b, z, f)))


class CarryTermsTests(unittest.TestCase):
    def test_discounts_units_and_both_faces(self):
        m, b, z, f = sample()
        r = carry.terms(m, b, dict(z, hurry=z['U']/2.), f)
        self.assertEqual(set(r), {'offset', 'slope', 'rush', 'shift', 'forward',
                                  'itol', 'gtol', 'err'})
        self.assertTrue(all(v.shape == (2,) for v in r.values()))
        assert_allclose(r['offset'], [(-.025-2.88-.25*.9375)/2., -2.2575/4.])
        assert_allclose(r['slope'], [1.21875, 1.03125])
        assert_allclose(r['shift'], [-.025, -.3625])
        assert_allclose(r['rush'], [.5, .5])
        assert_allclose(r['forward'], [1.6, 1.1])
        assert_allclose(r['itol'], [5.e-9, 2.5e-9])
        assert_allclose(r['gtol'], [2.5e-9, 1.25e-9])
        self.assertLess(r['err'].max(), 1.e-14)
        # An admissible nonzero scaled residual must not disappear in err.
        z['spot'][0] += 4.e-9
        self.assertAlmostEqual(carry.terms(m, b, z, f)['err'][0], 8.e-9, delta=2.e-15)

    def test_trial_derivative_across_kink(self):
        m, b, z, f = sample()
        r = carry.terms(m, b, z, f)
        # Direct level derivatives at new production, stock and spot. The
        # inherited cost at t+1 changes even though all future levels are fixed.
        for Q, I in ((2., .5), (1., .55), (1., .9), (3., .2)):
            S = I+.4
            ratio = (1.4+r['offset'][0]+r['slope'][0]*I/2.
                     -r['rush'][0]*max(0., (Q-S)/2.+r['shift'][0]))
            h1 = .8*(4.+.4)+.5*(.3-I)
            h2 = .8*(2.+.1)+.5*(.5-I)
            g = (2.8+.1+.25*I+.5*(I-.25)-max(0., .5*(Q-I-.25)-.1)
                 -(.75*h1+.1875*h2))
            self.assertAlmostEqual(ratio, g/2., places=13)

    def test_normalized_gates_and_product(self):
        m, b, z, f = sample()
        z['spot'][0] += 6.e-9  # raw passes, scaled gradient fails
        with self.assertRaisesRegex(ValueError, 'Euler'):
            carry.terms(m, b, z, f)
        for qref, extra in ((.25, 0.), (2., 3.)):
            m, b, z, f = sample()
            m.qref = qref
            z['spot'][1] += extra
            z['inv'][1] += 5.e-9
            z['plant_stock'][1] += 5.e-9
            z['ds'][1] -= 5.e-9
            with self.assertRaisesRegex(ValueError, 'Euler'):
                carry.terms(m, b, z, f)  # scaled stock or product alone fails

    def test_signed_origin_and_complete_support(self):
        m, b, z, f = sample()
        for bad in (dict(z, hurry=z['U']), dict(z, U=z['U']+.01),
                    dict(z, picked=z['picked']+.1), dict(z, held=z['held']+.01)):
            with self.assertRaisesRegex(ValueError, 'Euler'):
                carry.terms(m, b, bad, f)
        for bad in (dict(f, spot=f['spot'][:-1]), dict(f, U=f['U'].reshape(2, 8)),
                    dict(f, producer=np.zeros(16)), dict(f, inv=np.full(16, np.nan))):
            with self.assertRaises(ValueError):
                carry.terms(m, b, z, bad)


if __name__ == '__main__':
    unittest.main()
