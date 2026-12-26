"""Synthetic predecessor budget tests. No data archive or solved tree is required."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import delivery_budget as budget
from tests.test_lc_delivery_reverse import example


def family():
    t,x,u = example()
    m,p = t.m,t.m.p
    p.beta,p.labor_share,p.alpha_q,p.al,p.adjustment_q = .99,.6,.8,5.,.15
    m.A,m.c0,m.b,m.eta = 1.,SimpleNamespace(q=1.),2.,2.
    m.cscale,m.chi,m.kR,m.kB,m.k,m.u,m.xi = (.5,)*7
    m.expo,m.slopes = np.ones(3),np.full(3,1.6)
    m.mix,m.other = np.full(3,1./3.),np.full(3,.2)
    x[:,4],x[:,11],x[:,20:23] = 1.,-.2,1.
    return t,x,u


class DeliveryBudgetTests(unittest.TestCase):
    def test_interior_owner_floor_and_omitted_financial_consumption(self):
        t,x,u = family()
        r = budget.rev.reconstruct(t,x,u)
        a = budget.independent(t,x,u,r)
        self.assertEqual(r['status'],'compatible')
        self.assertEqual(a['reason'],'insufficient_worker_budget')
        self.assertGreater(a['other_floor'],a['other_ceiling'])
        self.assertEqual(a['status'],'contradicted')
        # Raising W's consumption changes only W's budget test. F is allowed
        # an arbitrarily small positive consumption at an unknown multiplier.
        u[:,7] = np.log(6.)
        b = budget.independent(t,x,u,r)
        self.assertEqual(b['status'],'compatible')
        u[:,10] = np.log(100.)
        self.assertEqual(b,budget.independent(t,x,u,r))
        self.assertAlmostEqual(b['other_floor'],
                               b['producer_floor']+b['downstream_floor']+b['cost_floor'])
        with self.assertRaisesRegex(ValueError,'Stale'):
            budget.independent(t,x,u,dict(r,bond_price=1.5))

    def test_costs_are_real_uses_only_and_curvature_is_checked(self):
        t,x,u = family()
        r = budget.rev.reconstruct(t,x,u)
        p,m = t.m.p,t.m
        expected = p.m_bar*np.exp(.2)
        expected += .7*(p.pj_bar*np.exp(-.13)+.5*p.chi_j*.7+p.congestion*(.4+.5))
        expected += .5*m.change*(.7-.5)**2 + .5*p.adjustment_c*(.58-r['old_order'])**2
        expected += p.storage_linear*(.12+m.e*.55/p.inventory_survival)+.5*p.storage_quadratic*.12**2
        self.assertAlmostEqual(budget.independent(t,x,u)['cost_floor'],expected)
        m.slopes[1] = .1
        bad = budget.independent(t,x,u)
        self.assertEqual((bad['status'],bad['reason']),('ineligible','unsupported_cost_curvature'))
        self.assertIsNone(bad['cash_margin'])
        m.slopes[1] = 1.6
        m.expo[0] = .9
        self.assertFalse(budget.costs_proved(m))

    def test_no_repricing_of_ineligible_or_incomplete_inputs(self):
        t,x,u = family()
        x[:,13] = -.5
        d = budget.independent(t,x,u)
        self.assertEqual(d['reason'],'reverse_downstream_debt_at_floor')
        self.assertIsNone(d['other_ceiling'])
        x[:,13] = 0.
        x[:,11] = -.6
        self.assertEqual(budget.independent(t,x,u)['reason'],'worker_debt_below_floor')
        with self.assertRaises(ValueError):
            budget.independent(t,x[:-1],u[:-1])
        x[:,11] = -.2
        x[:,20] = 0.
        self.assertEqual(budget.independent(t,x,u)['status'],'ambiguous')

    def test_budget_endpoints_and_ambiguity(self):
        p = SimpleNamespace(beta=.99,gamma=(1.,1.,1.,1.),labor_share=.6,debt_floors=(-.5,)*3)
        levels = np.tile([4.,.2,.3],(16,1))
        for face in (-.5,.25):
            r = budget.screen(p,levels,face,.99,2.,0.)
            endpoint = r['q_low'] if face<0. else r['q_high']
            self.assertAlmostEqual(r['payroll_ceiling'],r['worker_ceiling']+.5+face*endpoint,13)
            cost = r['other_ceiling']-r['other_floor']
            self.assertEqual(budget.screen(p,levels,face,.99,2.,cost)['status'],'ambiguous')
            self.assertEqual(budget.screen(p,levels,face,.99,2.,cost+1.e-5)['status'],'contradicted')

    def test_no_false_exclusion_on_feasible_budget_grid(self):
        # Generate the payroll allocation and the earlier face first. Select
        # spending below actual nonworker uses, including an omitted F amount.
        # These are witnesses for the inequalities, not full-equilibrium paths.
        count = 0
        for gamma,q,face,earlier,share,sector in product(
                (.5,1.,2.),(.8,.99,1.2),(-.5,-.2,.25),(-.5,-.3),(.3,.6,.8),(.05,.25)):
            p = SimpleNamespace(beta=.99,gamma=(gamma,1.4,2.,2.),labor_share=share,
                                debt_floors=(-.5,)*3)
            cw = 3.
            payroll = cw+q*face-earlier
            # p0 Y0 = sector*Y. The remaining spending is on B.
            output = (payroll-.01)/(share+(1.-share)*sector)
            other = output-cw
            self.assertGreater(other,0.)
            current = np.array([cw,.3*other,.2*other])
            mass = np.array([q*.8 if face==-.5 else q,q,q])
            # Use unequal child consumptions to reproduce the chosen SDF masses.
            g = np.array(p.gamma[:3])
            pattern = np.tile(np.array([[.8],[1.3]]),(8,1))
            child = current*pattern*(p.beta*np.mean(pattern**-g,axis=0)/mass)**(1./g)
            value = budget.screen(p,child,face,q,.75,.4*other)
            self.assertEqual(value['status'],'compatible')
            self.assertGreaterEqual(value['worker_ceiling'],cw)
            self.assertGreaterEqual(value['payroll_ceiling'],payroll)
            self.assertGreater(value['other_ceiling'],other)
            self.assertLess(value['other_floor'],other)
            count += 1
        self.assertEqual(count,324)


if __name__=='__main__':
    unittest.main()
