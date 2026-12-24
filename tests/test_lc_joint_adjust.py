"""Off-policy cost, budget and intertemporal derivative checks for the six operating cases."""
import unittest

import numpy as np

from scripts.lc_evidence import joint_adjust as ja, joint_paths as jp, ratio_paths


class JointAdjustmentTest(unittest.TestCase):
    def test_charge_and_margins(self):
        U = np.array([[.002,-.0005],[-.002,.001],[.002,.001],[-.004,-.001]])
        for s in (4,1):
            neutral = ja.Joint(dict(s=s,label='separate'))
            x = np.tile(neutral.center,(4,1))
            x[:,17:19] -= U
            y = np.tile(neutral.positive_anchor,(4,1))
            h = np.zeros((4,3))
            z0 = neutral.recover(x,y,h)
            for sign in ('plus','minus'):
                m = ja.Joint(dict(s=s,label=sign))
                L = (.5 if sign=='plus' else -.5)*np.sqrt(m.k*m.kI)
                H = np.array([[m.k,L],[L,m.kI]])
                self.assertGreater(np.linalg.eigvalsh(H).min(),0)
                z = m.recover(x,y,h)
                cost = .5*np.einsum('ni,ij,nj->n',U,H,U)
                margin = U@H
                np.testing.assert_allclose(z['total_adjustment'],cost,atol=2.e-16,rtol=0.)
                np.testing.assert_allclose(z['adjust_deriv'],margin[:,1],atol=2.e-14,rtol=0.)
                np.testing.assert_allclose(z['extra_plan_mc']+m.k*U[:,0],margin[:,0],atol=2.e-14,rtol=0.)
                delta = L*U.prod(1)
                bond = (z['next_bonds']-z0['next_bonds'])*z0['bond_price'][:,None]
                np.testing.assert_allclose(bond,delta[:,None]*[0,-1,0,1],atol=2.e-14,rtol=0.)
                np.testing.assert_allclose(z['raw_bond_sum']-z0['raw_bond_sum'],
                                           -delta/z0['bond_price'],atol=2.e-14,rtol=0.)

    def test_future_derivatives_use_actual_discount(self):
        # Off-anchor controls at each date, unequal next consumption and probabilities.
        probs = np.arange(1,17,dtype=float)/136.
        for s in (4,1):
            control = ja.Joint(dict(s=s,label='separate'))
            x = control.center[None].copy()
            x[0,17:19] -= [.002,-.003]
            future = np.tile(x,(16,1))
            future[:,17] += np.linspace(-.004,.004,16)
            future[:,18] += np.linspace(-.002,.002,16)
            y = control.positive_anchor[None].copy()
            v = np.tile(y,(16,1))
            v[:,8] *= np.linspace(.99,1.02,16)
            def evaluate(m):
                a = m.recover(x,y,np.zeros((1,3)))
                b = m.recover(future,v,np.zeros((16,3)))
                nxt = {k:r[None] for k,r in b.items()}
                return a,b,m.conditions(x,a,nxt,False,probs)
            z,w,base = evaluate(control)
            beta = control.p.beta*probs*(w['consumption'][:,1]/z['consumption'][0,1])**(-control.p.gamma[1])
            self.assertGreater(np.ptp(beta/probs),1.e-4)
            for label,sgn in [('minus',-1),('plus',1)]:
                m = ja.Joint(dict(s=s,label=label))
                L = sgn*.5*np.sqrt(m.k*m.kI)
                a,b,r = evaluate(m)
                expected = np.zeros(26)
                expected[2] = -L*(a['inv'][0]-x[0,18])*(a['q'][0]-x[0,17])/a['bond_price'][0]
                expected[3] = -L*(a['inv'][0]-x[0,18])
                expected[18] = -L/m.k*(beta@(b['inv']-future[:,18]))
                expected[19] = L*(a['q'][0]-x[0,17]-beta@(b['q']-future[:,17]))
                np.testing.assert_allclose(r-base,expected,atol=1.e-13,rtol=0.)

    def test_sampling(self):
        test = ratio_paths.driver()
        for key,(n,t,seed) in jp.DESIGNS.items():
            signs = test.tape(key)
            np.testing.assert_array_equal(signs,jp.tape(key))
            np.testing.assert_array_equal(signs[:,0],np.arange(n)%16)
            np.testing.assert_array_equal(signs[:,1:],np.random.default_rng(seed).integers(16,size=(n,t-1)))
            starts = jp.PLAN['starts'][key]
            self.assertTrue(all(b-a>=16 for a,b in zip(starts,starts[1:])) and starts[-1]+16<=t)
        self.assertEqual(len({seed for _,_,seed in test.DESIGNS.values()}),4)


if __name__=='__main__':
    unittest.main()
