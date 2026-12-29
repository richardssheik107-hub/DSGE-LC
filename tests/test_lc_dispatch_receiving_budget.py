import unittest
import numpy as np

from scripts.lc_evidence import dispatch_receiving_budget as g
from tests.test_lc_dispatch_buyer_inputs import fixture


def example():
    z={k:v[0] for k,v in fixture('2025-01').items()}
    z.update(chi=1.,eta=1.,gamma_W=1.)
    z['consumption_W']=z['wage']/z['nw']
    z['next_bond_W']=(z['wage']*z['nw']+z['old_bond_W']-z['consumption_W'])/z['bond']
    return z


class BudgetTest(unittest.TestCase):
    def test_restore(self):
        z=example()
        m,r=g.evaluate(z,z['flex'])
        for k in g.READBACK:
            self.assertAlmostEqual(z[k],r[k])
        self.assertAlmostEqual(m[-1],sum(z['owner_consumption']))

    def test_no_price_index_shortcut(self):
        z=example()
        z['omega']=.63
        w1=g.market(z,.35)
        w2=g.market(z,.44)
        self.assertLess(w2['wage'],w1['wage'])
        self.assertGreater(w2['pb'],w1['pb'])
        self.assertGreater(w2['output'],w1['output'])
        self.assertLess(w2['consumption_W'],w1['consumption_W'])

    def test_endpoint_bounds_with_kinks(self):
        z=example()
        z['al']=100.
        g.check_upper(z,.65,g.market(z,.65))
        xs=np.linspace(.21,.65,55)
        margins=np.stack([g.evaluate(z,f)[0] for f in xs])
        self.assertGreater(np.diff(margins,axis=0).min(),0.)

    def test_resource_cancels_transfers(self):
        z=example()
        m,_=g.evaluate(z,.61)
        z['charge']+=.013
        n,_=g.evaluate(z,.61)
        self.assertLess(n[0],m[0])
        np.testing.assert_array_equal(n[1:],m[1:])

    def test_cost_slope_keeps_unequal_inherited_stock(self):
        z=example()
        z.update(free0=.22,al=100.)
        f=.63
        slope=g.check_upper(z,f,g.market(z,f))
        def expense(s):
            return g.cost(z,z['free']+z['flex']-s,g.src.urgency(z,s),s)
        d=(expense(f+1.e-6)-expense(f-1.e-6))/2.e-6
        self.assertAlmostEqual(slope,z['P']/z['alpha_s']-d)

    def test_refuse_unverified_endpoint(self):
        z=example()
        z['al']=.02
        with self.assertRaises(ValueError):
            g.check_upper(z,.65,g.market(z,.65))

    def test_zero_flex_not_an_interior_solution(self):
        with self.assertRaises(ValueError):
            g.market(example(),0.)
