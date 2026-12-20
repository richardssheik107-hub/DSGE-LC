"""Independent contraction, truncation, custody and source checks for the operating candidate."""
from math import comb
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import operating_crosscheck as oc


class OperatingCrosscheckTests(unittest.TestCase):
    def test_record_and_failures(self):
        v = oc.validate(oc.read(oc.OUT))
        self.assertEqual(v['plan']['index'],114)
        self.assertEqual(v['plan']['case'],list(oc.jets.sr.designs())[114])
        self.assertLess(v['link']['gap'],1.e-11)
        self.assertEqual(v['results']['linear']['passed'],0)
        self.assertLess(v['results']['T5']['passed'],31)
        for tag,item in v['results'].items():
            self.assertEqual(item['n'],31)
            self.assertEqual(item['direct_count'],24)
            self.assertAlmostEqual(item['allocation']['assigned_min'][1],0.,places=13)
            np.testing.assert_allclose(item['allocation']['assigned_max'],
                                       item['allocation']['available'],atol=1.e-13,rtol=0.)
            self.assertEqual(item['paired_impact']['straddling'],8)
            pair = item['paired_impact']
            self.assertTrue(0.<pair['switch_range'][0]<=pair['mean']['switch']<=pair['switch_range'][1]<1.)
            m = pair['mean']
            self.assertAlmostEqual(m['new'],.5*(m['order_lo']+m['order_hi']))
            if tag=='R7':
                self.assertLess(item['risk_gap'],1.e-8)

    def test_wrong_case_or_changed_equilibrium_is_rejected(self):
        for label,value in [('ledger',.001),('direct_count',12),('variance',[0.,0.])]:
            record = oc.read(oc.OUT)
            record['results']['R7'][label] = value
            with self.assertRaises(ValueError):
                oc.validate(record)

    def test_independent_ray_coordinates(self):
        x = np.zeros((20,18))
        y = np.zeros((20,171))
        x[1,2] = .3
        y[7,0],y[3,1],y[0,-1] = .5,.125,.75
        m = SimpleNamespace(real=[x,y],hedges=[x[:2]])
        state = np.r_[[2.,3.,-1.],np.zeros(14),1.]
        observed = oc.ray(m,state)
        self.assertAlmostEqual(observed[0,2,0],.75)
        self.assertAlmostEqual(observed[1,0,1],-.3)
        self.assertAlmostEqual(observed[3,0,2],.75)
        self.assertAlmostEqual(observed[7,0,2],2.)
        self.assertAlmostEqual(observed[21,0,1],-.3)
        self.assertAlmostEqual(oc.reduce_ray(observed,False)[3],.75)

    def test_truncation_depends_on_risk_and_portfolio_order(self):
        # D=1+ax.  The highest state term drops one order earlier for positions.
        a = .28
        table = np.zeros((22,8,8))
        table[8,0,1] = a
        base = 1+a
        for k in (2,4,6):
            table[0,k,0] = 1.
            table[21,k,0] = 1.
        actual = oc.reduce_ray(table,True)
        for row,order in ((0,7),(21,6)):
            expected = sum(sum(comb(k-1,i)*a**i for i in range(order-k+1))/base**(k-1)
                           for k in (2,4,6))
            self.assertAlmostEqual(actual[row],expected)
        self.assertGreater(abs(actual[0]-actual[21]),.01)
        table[9,0,1] = -1.5
        with self.assertRaises(ValueError):
            oc.reduce_ray(table,True)

    def test_allocation_changes_lots_not_output(self):
        # Positive hurry, old free goods available, identical total contracts and prices.
        l = np.array([1.,1.])
        c = np.array([1.,.8])
        d = np.array([1.,.04])
        old = np.array([.12,.07])
        stock = np.array([.16,.10])
        e = .25*(.75*c+.25*l)/.99
        total = .75*l+e+d+stock-old
        a,gap,floor = oc.allocation(total,old,d,l,l,c,stock,.99)
        self.assertLess(gap,1.e-13)
        self.assertGreater(floor,-1.e-14)
        np.testing.assert_allclose(a['assigned_min'],[0.,.03])
        np.testing.assert_allclose(a['assigned_max'],[.12,.07])
        np.testing.assert_allclose(a['width']*total,[.12,.04])
        np.testing.assert_allclose(a['prior_min']+a['new_share']+a['flexible_max']+a['free_share'],1.)
        np.testing.assert_allclose(a['prior_max']+a['new_share']+a['flexible_min']+a['free_share'],1.)
        np.testing.assert_allclose(a['own_min']+a['toll'],a['prior_min']+a['new_share'])

    def test_ineligible_old_inventory_detected(self):
        a = np.array([1.])
        old = .5*a
        q = .75*a+.25*a/.99+.3*a+.1*a-old
        _,_,floor = oc.allocation(q,old,.3*a,a,a,a,.1*a,.99)
        self.assertLess(floor,0.)


if __name__=='__main__':
    unittest.main()
