from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_storage_verify as audit


def fixture(depth=2):
    p = SimpleNamespace(inventory_survival=.99,beta=.95,gamma=(1.,2.),
                        storage_linear=.03,storage_quadratic=.2)
    m = SimpleNamespace(p=p,share=.25,u=.3,factor=1.,c0=SimpleNamespace(q=10.,spot=2.),
                        qref=3.,pref=4.,prob=np.full(16,1./16.))
    rows = []
    spot = 2.
    for j in range(depth+1):
        one = np.ones(8**j)
        # Both old inventories are positive. Choose quotes by the exact
        # no-rush recurrence at this constant-inventory, constant-SDF point.
        rows.append(dict(spot=spot*one,q=one,inv=1.5*one,U=0.*one,batch_new=.9*one,
                         client=.4*one,earmarked=.4*one,ds=.085*one,producer=one,prior=1.5*one))
        spot = (spot+.03+.2*1.5)/(.99*.95)
    return m,rows,[r['inv'].copy() for r in rows]


class StorageVerifyTests(TestCase):
    def test_original_equilibrium_closes_for_both_calendars(self):
        for depth in (2,3):
            with self.subTest(depth=depth):
                m,rows,stocks = fixture(depth)
                result = audit.verify(m,rows,stocks)
                self.assertLess(result['error'],1.e-14)
                self.assertLess(result['parity'],1.e-14)
                self.assertAlmostEqual(result['minimum_ds'],.085)
                self.assertEqual(result['minimum_stock'],1.5)
                self.assertEqual(result['maximum_shift'],0.)
                self.assertTrue(all(type(x) is float for x in result.values()))

    def test_returns_negative_terminal_dispatch_and_negative_dynamic_stock(self):
        m,rows,stocks = fixture()
        stocks[1][0] = -.1
        result = audit.verify(m,rows,stocks)
        self.assertAlmostEqual(result['minimum_ds'],1.+.99*(-.1)-1.5-.9)
        self.assertEqual(result['minimum_stock'],-.1)
        self.assertEqual(result['maximum_shift'],0.)
        self.assertGreater(result['error'],0.)

    def test_nonuniform_discount_and_updated_rush_against_scalar_formula(self):
        m,rows,stocks = fixture()
        p = m.p
        rows[2]['producer'] = np.tile(np.linspace(.9,1.2,8),8)
        rows[2]['q'][::8] = 7.
        rows[2]['ds'][::8] += 6.
        rows[2]['U'][::8] = m.u*max(m.share*(7.-.8-1.5)-(1.-m.share)*.99*1.5,0.)
        stocks[0][:] = .04
        stocks[1][0] = 1.55
        stocks[1][1:] = .03

        def independently_calc(inv):
            result = 0.
            for j,i in enumerate(inv[1]):
                def u(q,current,previous):
                    return .3*max(.25*(q-.8-current)-.75*.99*previous,0.)
                quotes = rows[2]['spot'][8*j:8*j+8]
                quantities = rows[2]['q'][8*j:8*j+8]
                consumption = rows[2]['producer'][8*j:8*j+8]
                cash = sum(p.beta/c**2*(.99*(price+.75*u(q,1.5,i))+.2*(1.5-i))
                           for price,q,c in zip(quotes,quantities,consumption,strict=True))/8.
                g = rows[1]['spot'][j]+.03+.2*i+.2*(i-inv[0][0])-.25*u(1.,i,inv[0][0])-cash
                scaled_i,scaled_g = i/3.,g/4.
                result = max(result,abs(min(scaled_i,scaled_g)),abs(i if scaled_i<scaled_g else g),
                             abs(min(i,g)),abs(min(i,0.)),abs(min(g,0.)),abs(i*g))
            return result

        out = audit.verify(m,rows,stocks)
        self.assertAlmostEqual(out['error'],max(independently_calc(stocks),
                                               independently_calc([r['inv'] for r in rows])))
        self.assertLess(out['parity'],1.e-14)
        self.assertAlmostEqual(out['maximum_shift'],.05)

    def test_rejects_bad_layers_nonfinite_values_or_changed_frozen_endpoint(self):
        m,rows,stocks = fixture()
        stocks[-1][0] += .01
        with self.assertRaisesRegex(ValueError,'Fixed original terminal'):
            audit.verify(m,rows,stocks)
        stocks[-1][:] = rows[-1]['inv']
        with self.assertRaisesRegex(ValueError,'Finite aligned'):
            audit.verify(m,rows,[stocks[0],stocks[1][:-1],stocks[2]])
        stocks[1][0] = np.nan
        with self.assertRaisesRegex(ValueError,'Finite aligned'):
            audit.verify(m,rows,stocks)
        stocks[1][:] = rows[1]['inv']
        rows[2]['ds'][0] += .01
        with self.assertRaisesRegex(ValueError,'Original future storage'):
            audit.verify(m,rows,stocks)

    def test_requires_original_equal_probability_kernel(self):
        m,rows,stocks = fixture()
        m.prob[:2] = [.01,.115]
        with self.assertRaisesRegex(ValueError,'equally likely shocks'):
            audit.verify(m,rows,stocks)
