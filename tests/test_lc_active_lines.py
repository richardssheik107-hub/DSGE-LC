import unittest

import numpy as np

from scripts.lc_evidence import active_lines as model


class ActiveLineTests(unittest.TestCase):
    def test_static_envelope(self):
        q = np.array([.06,.155,.23,.45,.48])
        K = np.array([.41,.7,1.11,.57,.9])
        for eta in model.PLAN['lambdas']:
            m = model.Lines(dict(next(model.designs()),elasticity=eta))
            a = K*(q/K)**eta
            V,mc,H,R,J = m.line_cost(q,K,a,a)
            p = m.p
            y = p.alpha_q*(q/K)**p.nu_q
            np.testing.assert_allclose(V,q*y/(1+p.nu_q),rtol=1e-13)
            np.testing.assert_allclose(mc,y,rtol=1e-13)
            np.testing.assert_allclose(R,p.nu_q*y*q/K/(1+p.nu_q),rtol=1e-13)
            np.testing.assert_allclose(H,0.,atol=1e-14)
            self.assertTrue(np.all((a>q)&(K>a)))
            for s in [.99,1.01]:
                self.assertTrue((m.line_cost(q,K,a*s,a)[0]>V).all())

    def test_marginal_conditions(self):
        m = model.Lines(list(model.designs())[-1])
        x = np.array([.235,.781,.362,.37])
        V,c,a,r,j = m.line_cost(*x)
        derivative = model.grid.rv.b.op.re.complex_jacobian(
             lambda x:np.array([m.line_cost(*x)[0]]),x)
        np.testing.assert_allclose(derivative[0],[c,-r,a,-j],rtol=1e-12)
        self.assertAlmostEqual(V,derivative[0]@x)

    def test_chosen_today_or_next(self):
        for delayed in (0,1):
            m = model.Lines(dict(next(model.designs()),friction=1.,lag=delayed))
            x = m.center[None].copy()
            y = m.positive_anchor[None].copy()
            y[:,19] *= 1.02
            z = m.recover(x,y,np.zeros((1,3)))
            t = m.successors(x,z)
            np.testing.assert_allclose(t[0,:,20],m.A*1.02)
            np.testing.assert_allclose(z['active'],m.A*(1. if delayed else 1.02))
            if delayed:
                np.testing.assert_allclose(t[0,:,21],m.A)
            c = model.grid.rv.Reserved(**dict(model.grid.SCOPE['chosen'],advance=m.e))
            old = c.recover(x[:,:20],y[:,:19],np.zeros((1,3)))
            delta = z['cq']-old['cq']
            change = (z['next_bonds']-old['next_bonds'])*z['bond_price'][:,None]
            np.testing.assert_allclose(change,delta[:,None]*np.array([0,-1,0,1]),atol=1e-14)
