"""Stationary closure, independent primal checks and changing ownership shares."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from scripts.lc_evidence import toll_choice as tc


class Tolling(unittest.TestCase):
    def test_shared_anchor(self):
        for code in tc.tm.qp.NAMES:
            a,b=[tc.Choice(tc.CASES[code+'_'+policy]) for policy in ('fixed','free')]
            np.testing.assert_allclose(a.center,b.center,atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(a.positive_anchor,b.positive_anchor,atol=1.e-13,rtol=0.)
            for m in [a,b]:
                self.assertAlmostEqual(m.ded,m.theta,places=12)
                self.assertAlmostEqual(m.xi,m.pref/m.qref,places=12)
                z=m.recover(m.center[None,:],m.positive_anchor[None,:],np.zeros((1,3)))
                self.assertAlmostEqual(z['charge'][0],0.,places=12)
                self.assertAlmostEqual(z['fraction'][0],m.tau,places=13)
                self.assertLess(m.anchor_check['peak'],1.e-10)

    def test_customer_problem(self):
        for code in tc.tm.qp.NAMES:
            m=tc.Choice(tc.CASES[code+'_free'])
            for dq,op,dm in [(.995,1.002,.003),(1.006,.994,-.005)]:
                q,a=dq*m.c0.q,op*m.A
                X=m.c0.commitment*(1-m.e+m.e/m.loss)
                def cost(t):
                    load=(q-t-m.r0*m.other.sum()*a+dm*a*np.sum(m.other*m.expo/m.slopes))/(a*m.H)
                    w=m.r0+(load-m.expo*dm)/m.slopes
                    c=m.g0+m.mc0*(w-m.r0)+.5*m.slopes*(w-m.r0)**2+dm*m.expo*w
                    y=t/a/m.ded
                    f=m.g0+m.mc0*(y-m.r0)+.5*m.curve*(y-m.r0)**2+dm*y
                    return a*(c@m.other+m.ded*f)+.5*m.xi*(t-m.theta*q)**2
                free=tc.optimum(m,q,a,dm)
                ans=minimize_scalar(cost,method='bounded',bounds=(0.,X),options={'xatol':1.e-13})
                self.assertTrue(ans.success)
                self.assertAlmostEqual(ans.x,free,places=8)
                self.assertLessEqual(cost(free),cost(m.tau*X))
                self.assertAlmostEqual((cost(free+1.e-5)-cost(free-1.e-5))/2.e-5,0.,places=10)
                if code=='same_all':
                    self.assertAlmostEqual(free,m.theta*q,places=12)

    def test_without_price_wedge(self):
        for key,case in tc.CASES.items():
            m=tc.Choice(case)
            x=m.center[None,:]+np.pad(m.eps*np.array(m.p.shock_scales),((0,0),(0,m.ns-4)))
            y=np.tile(m.positive_anchor,(16,1))
            y[:,0]*=1.+m.eps[:,0]*.002
            z=m.recover(x,y,np.zeros((16,3)))
            np.testing.assert_allclose(z['client']+z['earmarked']+z['inv'],z['physical'])
            np.testing.assert_allclose(z['toll']+z['committed_own']+z['unassigned'],z['q'])
            np.testing.assert_allclose(z['client'],z['fraction']*m.e*z['due_next']/m.loss)
            if case['flexible']:
                self.assertLess(np.max(abs(z['charge'])),1.e-12)
                self.assertGreater(np.ptp(z['fraction']),1.e-5)
                if key=='same_all_free':
                    for i,k in enumerate(tc.mr.rd.ROUTES):
                        np.testing.assert_allclose(z['q_'+k],m.shares[i]*z['q'],rtol=0.,atol=1.e-14)
            else:
                self.assertLess(np.ptp(z['fraction']),1.e-12)
                self.assertGreater(np.max(abs(z['charge'])),1.e-5)
