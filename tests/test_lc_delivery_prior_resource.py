"""Artificial #504 controls. No solved or commercial observations."""
import unittest

from tests.test_lc_delivery_production import production
from scripts.lc_evidence import delivery_prior_resource as res
import numpy as np

def artificial():
    t,x,u=production()
    m,p=t.m,t.m.p
    m.end,m.now,m.later=0.,.5,.5
    m.primitive=[.06,.06,.09,.02]
    p.beta,p.collateral_bar,p.omega_bar=.99,.2,.35
    p.labor_share,p.alpha_s,p.alpha_c=.6,.15,.1
    p.labor_weight=p.labor_elasticity_power=1.
    p.fixed_factor,p.phi,p.ab,p.a0,p.al,p.epsilon=1.,.15,1.8,1.5,5.,1.5
    m.kI,m.u,m.theta,m.xi=10.,.9,.27,1.2
    p.adjustment_q,m.k=.15,2.5
    x[:,11:14]=[-.1,-.2,-.1]
    return t,x,u


class ResourceTests(unittest.TestCase):
    def test_high_financial_consumption_violates_resources_after_reverse_and_production(self):
        t,x,u=artificial()
        u[:,10]=4.
        r=res.rev.reconstruct(t,x,u)
        self.assertEqual(r['status'],'compatible')
        self.assertEqual(res.production.independent(t,x,u,r)['status'],'compatible')
        out=res.independent(t,x,u,r)
        self.assertEqual((out['status'],out['reason']),('contradicted','resource_shortfall'))
        for case in out['branches'].values():
            self.assertGreater(case['collateral_gap'],0.)
            self.assertLess(case['available'],case['cost_lower'])
            self.assertEqual(case['rush'],0.)
            self.assertAlmostEqual(case['spot'],case['net'])

    def test_one_sign_is_insufficient_and_initialization_is_separate(self):
        t,x,u=artificial()
        u[:,10]=.1
        result=res.independent(t,x,u)
        self.assertEqual(result['branches']['negative']['status'],'contradicted')
        self.assertEqual(result['branches']['positive']['status'],'compatible')
        self.assertEqual(result['history_status'],'compatible')
        self.assertEqual(result['status'],'compatible')
        u[:,10]=-1.
        result=res.independent(t,x,u)
        self.assertEqual(result['history_status'],'contradicted')
        self.assertEqual(result['history_reason'],'resource_surplus')
        self.assertEqual(result['status'],'compatible')
        self.assertEqual(res.union(['contradicted','ambiguous']),'ambiguous')

    def test_both_saturation_segments_and_monotone_demand(self):
        t,x,u=artificial()
        r=res.rev.reconstruct(t,x,u)
        pr=res.production.independent(t,x,u,r)
        c=res.Curve(t.m,x[0],r,pr)
        vals=[c.point(n) for n in [.9,1.,1.12,1.2,1.3,1.5]]
        self.assertEqual(vals[0]['toll'],c.cap)
        self.assertGreater(c.dispatch(vals[0])[2],0.)
        np.testing.assert_allclose(c.dispatch(c.point(1.67))[1],t.m.usable)
        for v in vals:
            h,own,rent=c.dispatch(v)
            self.assertAlmostEqual(c.O@own+v['toll'],c.Q)
            self.assertAlmostEqual(h-v['h0'],rent)
            self.assertAlmostEqual(rent*(c.cap-v['toll']),0.)
        scores=[res.market(t.m.p,.35,c.Q,v['sales'],v['due'],v['spot'],.6)[0] for v in vals]
        self.assertTrue(np.all(np.diff(scores)>0.))
        self.assertTrue(np.all(np.diff([v['toll'] for v in vals])<=0.))

    def test_signed_initialization_does_not_require_an_observed_grandparent(self):
        t,x,u=artificial()
        x[:,5]=.05
        t.m.p.adjustment_c=.001
        u[:,10]=.1
        r=res.independent(t,x,u)
        self.assertEqual(r['history_status'],'contradicted')
        self.assertEqual(r['registered_status'],'contradicted')
        self.assertEqual(r['status'],'compatible')
        strong,weak=r['branches']['positive'],r['branches']['positive_open']
        self.assertEqual(strong['reason'],'earlier_order')
        self.assertEqual(weak['status'],'compatible')
        for k in ('omega','net','prior_stock','sales','available'):
            self.assertEqual(strong[k],weak[k])
        self.assertGreaterEqual(weak['cost_upper'],strong['cost_upper'])
        # A prior output of three with prior plan .88 is possible in this
        # adjustment subproblem only when the earlier capacity cap is removed.
        _,_,restricted=res.adjusted_cost(1.,0.,.15,2.5,1.1)
        _,_,loose=res.adjusted_cost(1.,0.,.15,2.5)
        self.assertAlmostEqual(restricted,.0795)
        self.assertLess(restricted,.318)
        self.assertGreater(loose,.318)

    def test_rejects_stale_price_bad_order_and_unsupported_domains(self):
        t,x,u=artificial()
        r=res.rev.reconstruct(t,x,u)
        with self.assertRaises(ValueError):
            res.independent(t,x,u,dict(r,bond_price=.123))
        with self.assertRaises(ValueError):
            res.independent(t,x[::-1],u[::-1])
        with self.assertRaises(ValueError):
            res.independent(t,x[:-1],u[:-1])
        x[:,24]=.1
        with self.assertRaises(ValueError):
            res.independent(t,x,u)

    def test_bond_floor_stock_corner_and_strict_parent_collateral(self):
        t,x,u=artificial()
        x[:,11]=t.m.p.debt_floors[0]
        self.assertEqual(res.independent(t,x,u)['reason'],'worker_at_floor')
        self.assertEqual(res.independent(t,x,u)['registered_status'],'ineligible')
        x[:,11]+=res.EPS/2.
        self.assertEqual(res.independent(t,x,u)['status'],'ambiguous')
        t,x,u=artificial()
        x[:,18]=0.
        self.assertEqual(res.independent(t,x,u)['reason'],'stock_corner')
        t,x,u=artificial()
        x[:,14]=10.
        out=res.independent(t,x,u)
        self.assertEqual((out['status'],out['reason']),('contradicted','collateral'))

    def test_convex_adjustment_bounds_contain_actual_spending(self):
        Q,aq,k=.2,.15,2.5
        for old in (.001,.05,.22):
            for prior in (.01,.15,1.):
                forcing=aq*(Q-old)+k*(Q-prior)
                width,lo,hi=res.adjusted_cost(Q,forcing,aq,k,.3)
                actual=.5*(aq*(Q-old)**2+k*(Q-prior)**2)
                self.assertGreater(width,0.)
                self.assertLessEqual(lo,actual+1.e-14)
                self.assertGreaterEqual(hi,actual-1.e-14)


if __name__=='__main__':
    unittest.main()
