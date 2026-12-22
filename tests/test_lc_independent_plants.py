"""Independent primal and envelope checks of the three-plant problem."""
import unittest

import numpy as np
from scipy.optimize import minimize

from scripts.lc_evidence import plant_audit as pa

pd = pa.pd


def demand(m,q,K,t,dm,A,previous):
    """Solve the unreduced allocation rather than using the common marginal cost."""
    own = (m.shares-m.mix*m.ded)*A
    toll = m.mix*m.ded*A
    r0 = m.c0.q/m.A
    mc = m.p.alpha_q*r0**m.b
    def expense(amount,cap,slope,exposure):
        x = amount/cap
        return np.sum(cap*(mc*r0/(1+m.b)+mc*(x-r0)+.5*slope*(x-r0)**2)+amount*dm*exposure)
    def total(nt):
        n = np.r_[nt,q-t-sum(nt)]
        return (expense(n,own,m.slopes,m.expo)+expense(t*m.mix,toll,mc*m.b/r0,1.)+
                np.dot(m.shares,m.cscale/m.eta*K*(A/K)**m.eta+m.chi/2*(A-previous)**2/K))
    sol = minimize(total,(q-t)*(own/own.sum())[:2],method='BFGS',tol=1.e-9)
    n = np.r_[sol.x,q-t-sum(sol.x)]
    if max(abs(sol.jac))>1.e-7 or min(n)<=0 or max(n/own)>m.usable:
        raise ValueError('Numerical allocation')
    return float(sol.fun),n


class PlantChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = pd.Plants('214_buffer')

    def test_envelope(self):
        m = self.m
        prev = m.A*np.array([.998,1.004,1.])
        q,t = m.c0.q*1.005,m.ded*m.c0.q*.992
        arg = np.array([q,m.K,t,m.A*1.01,m.A*.984,m.A*1.007])
        def f(x):
            return demand(m,*x[:3],.003,x[3:],prev)
        v = pd.compute(m,*arg[:3],.003,arg[3:],prev)
        bill,n = f(arg)
        self.assertAlmostEqual(bill,v['bill'],places=10)
        np.testing.assert_allclose(n,v['own'],atol=1.e-7)
        h = 2.e-6
        fd = [(f(arg+h*e)[0]-f(arg-h*e)[0])/(2*h) for e in np.eye(6)]
        np.testing.assert_allclose(fd,[v['mc'],-v['rent'],v['fee'],*(m.shares*v['entry'])],atol=1.e-7)

    def test_original_nesting(self):
        for k in pd.NAMES:
            m = pd.Plants(k)
            b = pd.mr.Margins(pd.mr.design(k))
            y = m.positive_anchor.copy()
            y[0] *= 1.001
            y[19:22] *= .995
            x = m.center.copy()
            x[1] += .01
            h = np.zeros((1,3))
            z = m.recover(x[None],y[None],h)
            u = b.recover(x[None,:21],y[None,:20],h)
            for name in ['cq','next_bonds','active','delta_MC','delta_rent','charge','fee',
                         'q_sc','q_mica','q_salt']:
                np.testing.assert_allclose(z[name],u[name],atol=1.e-12)
            g = sum(w*z['entry_'+j] for w,j in zip(m.shares,pd.LABELS,strict=True))
            np.testing.assert_allclose(g,u['activation'],atol=1.e-12)

    def test_current_prior_and_failure(self):
        m = self.m
        x = m.center[None].copy()
        y = m.positive_anchor[None].copy()
        y[0,20] *= .99
        h = np.zeros((1,3))
        z = m.recover(x,y,h)
        s = pa.detail(m,x,z)
        self.assertGreater(s['floor'][0],0.)
        self.assertLess(s['error'][0],1.e-12)
        for key in ['entry_mica','change_salt','fee','toll_sc','dispatch_rent','feed_mica']:
            bad = dict(z)
            bad[key] = z[key]+.001
            self.assertGreater(pa.detail(m,x,bad)['error'][0],1.e-5)
        nxt = m.successors(x,z)
        np.testing.assert_allclose(nxt[0,:,21],y[0,20])
        y[0,20] *= .5
        bad = m.recover(x,y,h)
        self.assertLess(pa.detail(m,x,bad)['floor'][0],0.)

    def test_high_order_and_audit(self):
        engine = pa.pj.engine('214_buffer')
        obj = engine.Jets()
        obj.extend()
        obj.extend()
        m = obj.policy
        engine.prepare(m)
        f = pa.qp.frozen_class(engine)(m,False)
        x = m.base[None]+np.pad(m.eps*.01,((0,0),(0,m.ns-4)))
        records = list(pa.audit(m,x,f))
        self.assertEqual(len(records),16)
        self.assertLess(max(r['peak'] for r in records),1.e-6)
        self.assertGreater(max(r['peak'] for r in records),pa.PLAN['limit'])
        self.assertLess(max(r['raw']['six_cells_next'] for r in records),1.e-12)
