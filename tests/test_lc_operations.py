import unittest
import numpy as np

from scripts.lc_evidence import operations_audit as au, operations_share as cap
from scripts.lc_evidence import operations_risk as risk
from scripts.lc_evidence.record import read

op = au.op


class TestOperations(unittest.TestCase):
    def test_branches_and_numerical_derivatives(self):
        grid = au.grid.validate(read(au.grid.OUT))
        audit = au.validate(read(au.OUT))
        self.assertEqual(grid['failures'],[])
        self.assertEqual(sum(t['raw_failures'] for t in audit['checks']),576)
        self.assertLess(grid['cases'][0]['diagnostics']['baseline'],1e-11)
        zeros = [t for t in grid['cases'] if not t['anchor']['inventory']]
        self.assertEqual(len(zeros),16)
        self.assertEqual([t['id'] for t in zeros if t['moments']['corr']>0],[24,25,28,29])
        self.assertFalse(any(t['moments']['corr']>0 and t['anchor']['inventory'] for t in grid['cases']))

    def test_recompute_ces_and_owner_budgets(self):
        for j in [0,10,25,35]:
            m,h,_ = op.solve(list(op.designs())[j])
            x = m.moving_center(h['coefficients'])[None].copy()
            x[0,:4] += m.eps[0]*.01
            x[0,17] *= 1.03
            x[0,18] += .002
            if m.notice:
                x[0,-1] = .019
            f = lambda y:m.controls(h['coefficients'],y)
            v = list(au.audit(m,x,f))[0]['raw']
            self.assertLess(max(abs(v[k]) for k in ('E33.budget_W','E33.budget_I','E33.budget_D',
                    'E25.LC_market','E37.CES_demand_0','E37.CES_demand_B','S_transition','I_transition')),1e-12)
            self.assertLess(au.differences(m,h)[-1],2e-7)
            self.assertAlmostEqual(f(x)['omega'][0],1/(1+(1/m.p.omega_bar-1)*np.exp(-x[0,-1 if m.notice else 0])))

    def test_two_period_shipping_cost_gradient(self):
        m = op.Operations(**list(op.designs())[10])
        a,d = m.p.inventory_survival,m.share
        w = np.array([.38,.56])
        p = np.array([.57,.62])
        plus = np.array([.2,.23])
        now = np.array([.215,.013,.207])
        def profits(x):
            q,i,s = x
            delivery = q+.01-i
            future = plus+a*i-.011
            cost = m.k*(q-.203)**2/2 + m.u*max(0,d*delivery-.01)**2/2
            later = m.k*(plus-s)**2/2 + m.u*np.maximum(d*future-a*i,0)**2/2
            return .59*delivery-cost+w@(p*future-later)
        h = np.eye(3)*1e-6
        dq,di,ds = [(profits(now+t)-profits(now-t))/2e-6 for t in h]
        q,i,s = now
        r = m.u*max(0,d*(q+.01-i)-.01)
        future = m.u*np.maximum(d*(plus+a*i-.011)-a*i,0)
        self.assertAlmostEqual(dq,.59-m.k*(q-.203)-d*r,9)
        self.assertAlmostEqual(di,-.59+d*r+a*w@(p+(1-d)*future),9)
        self.assertAlmostEqual(ds,m.k*w@(plus-s),9)

    def test_chronological_gap(self):
        from scripts.lc_evidence import operations_omit as omit
        s = omit.validate(read(omit.OUT))
        self.assertLess(max(t['upper'] for t in s['cases']),.40)
        x = np.array([1.,0.,-1.])[:,None]
        self.assertEqual(omit.gram(x,x,1)[0,0,2],0)

    def test_exact_impact_shares(self):
        from scripts.lc_evidence import operations_flow as flows
        v = flows.validate(read(flows.OUT))
        for t in v['groups']:
            self.assertGreater(t['stock_fraction'],.39)
            self.assertLess(t['stock_fraction'],.41)
            self.assertLess(t['response'][1][1],0)
        z = np.array(list(flows.product([-1.,1.],repeat=4)))
        p = z[:,0]+2*z[:,1]*z[:,2]
        q = z[:,0]+z[:,1]*z[:,2]
        y = np.column_stack([p,q,-q,2*q,q,q,p])
        rec = flows.decompose(y,z)
        self.assertAlmostEqual(rec['interactions'],2/np.sqrt(10))
        with self.assertRaises(ValueError):
            flows.decompose(y,z[::-1])

    def test_holdout(self):
        from scripts.lc_evidence import operations_start as paired
        v = paired.validate(read(paired.OUT))
        self.assertEqual(v['groups'][0]['inherited'],0)
        self.assertGreater(v['groups'][0]['first_low'],0)
        self.assertEqual(sum(g['paths']['n'] for g in v['groups']),2070)
        r = read(risk.OUT)['paths']
        self.assertEqual(r['T7']['failed'],3)
        self.assertEqual(r['R7']['failed'],0)

    def test_variance_ceiling(self):
        v = cap.validate(read(cap.OUT))
        for item in v['cases']:
            z = item['results']
            for k in ['both','late','early']:
                self.assertLessEqual(z[k+'_equal']['lo'],z[k+'_separate']['hi']+1e-8)
        A = np.eye(4)[None]
        R = np.diag([.2,.4,.2,.4])[None,None]
        w = cap.bounds(A,R)
        self.assertAlmostEqual(w['hi'],.75,8)
        w['dual'][0][0] = 0
        with self.assertRaises(ValueError):
            cap.evaluate_proof(A,R,w)

    def test_lag_block_with_endpoints(self):
        a = np.arange(9,dtype=float)**2
        b = np.sin(a)
        x = np.vstack([a-a.mean(),b-b.mean()])
        y = np.vstack([np.pad(x,((0,0),(1,0))),np.pad(x,((0,0),(0,1)))])
        z = au.grid.lag.forms(a[:,None],b[:,None])[:,0,0]
        # First two entries correspond to the prior date.
        np.testing.assert_allclose(cap.block(z),y@y.T/8,rtol=1e-11,atol=1e-10)

    def test_jet_recursion_and_portable_summary(self):
        a = risk.jets.Jets()
        self.assertLess(a.extend()['linear_solve_error'],1e-11)
        m = a.policy
        x = np.tile(m.base,(16,1))
        x[:,:4] += m.eps*.01
        control = risk.rat.Frozen(m,False)
        risk.jets.prepare(m)
        obs = list(au.audit(m,x,control))
        v = risk.validate(read(risk.OUT))
        self.assertAlmostEqual(max(t['peak'] for t in obs),v['impact']['T2']['peak'],11)
        self.assertLess(v['impact']['T6']['peak'],1e-8)
        self.assertGreater(v['impact']['T4']['peak'],1e-8)
        self.assertEqual(len(obs),16)
        self.assertEqual(len(m.eps),16)


if __name__=='__main__':
    unittest.main()
