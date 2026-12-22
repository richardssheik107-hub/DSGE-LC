"""Synthetic derivative and ledger checks. No licensed observations are needed."""
import unittest
from copy import deepcopy

import numpy as np
from scipy.optimize import minimize

from scripts.lc_evidence import marginal_report as report
from scripts.lc_evidence.record import read

mr,ms,ma,lim = report.mr,report.ms,report.ma,report.lim


def model(name):
    return mr.Margins(mr.design(name))


def expense(m,q,a,t,dm):
    """Optimize in the three own tonnages instead of using their analytic shares."""
    def out(y):
        r = y/(m.other*a)
        j = r-m.r0
        own = a*m.other*(m.g0+m.mc0*j+.5*m.slopes*j*j)+dm*m.expo*y
        w = t/(m.ded*a)-m.r0
        toll = m.ded*a*(m.g0+m.mc0*w+.5*m.curve*w*w)+dm*t
        return (sum(own)+toll-q*(dm+m.p.alpha_q*(q/a)**m.b/(1+m.b)))
    start = (q-t)*m.other/(1-m.ded)
    res = minimize(out,start,method='SLSQP',bounds=[(0,h) for h in m.usable*a*m.other],
                   constraints={'type':'eq','fun':lambda y:y.sum()-q+t},
                   options={'ftol':1.e-15,'maxiter':100})
    if not res.success:
        raise ValueError(res.message)
    return res.fun,res.x


class MarginalRoutes(unittest.TestCase):
    def test_conditional_optimum_and_three_derivatives(self):
        for name in mr.MAIN:
            m = model(name)
            q,a,t,dm = m.c0.q*1.01,m.A*.997,m.c0.q*m.ded*1.02,.004
            cost,mc,fee,entry,unit = mr.increments(m,q,a,t,dm)
            check,qty = expense(m,q,a,t,dm)
            self.assertAlmostEqual(cost,check,places=12)
            daily = m.other*a*(m.r0+(unit-dm*m.expo)/m.slopes)
            np.testing.assert_allclose(qty,daily,atol=1.e-7,rtol=0.)
            for j,target in enumerate([mc,entry,fee]):
                h = 1e-25
                v = np.array([q,a,t,dm],complex)
                v[j] += h*1j
                self.assertAlmostEqual(mr.increments(m,*v)[0].imag/h,target,places=11)
                h = 2e-6
                u = np.array([q,a,t,dm])
                b = np.eye(4)[j]*h
                external = (expense(m,*(u+b))[0]-expense(m,*(u-b))[0])/(2*h)
                self.assertAlmostEqual(external,target,places=7)

    def test_equal_exposure_aggregate_invariance(self):
        test = []
        for name in ('same_all','124_all','214_all'):
            m = model(name)
            test.append(mr.increments(m,.212,.281,.041,.005)[:4])
        np.testing.assert_allclose(test[1:],np.tile(test[0],(2,1)),atol=2.e-15,rtol=0.)
        self.assertGreater(np.ptp([model(n).slopes[1] for n in ('124_all','214_all')]),.2)

    def test_quantity_identity_optimistic_bound_and_tamper(self):
        for name in mr.MAIN:
            m = model(name)
            x = m.center[None].copy()
            x[:,1] += .012
            y = m.positive_anchor[None].copy()
            y[:,0] *= 1.02
            y[:,2] *= .995
            z = m.recover(x,y,np.zeros((1,3)))
            flow = ma.detail(m,x,z)
            self.assertLess(flow['error'][0],1.e-12)
            self.assertGreater(flow['floor'][0],0)
            q = np.array([z['q_'+key][0] for key in mr.rd.ROUTES])
            a,t = z['active'][0],z['toll'][0]
            dm = z['m'][0]-m.p.m_bar
            x0 = np.r_[1-m.r0*a/q.sum(),t/q.sum()-m.ded,a*dm/q.sum()]
            np.testing.assert_allclose(m.shares+ms.components(m)@x0,q/q.sum(),atol=1.e-13)
            poly = lim.region(m,m.shares,False)
            np.testing.assert_allclose(poly[0]+poly[1]@np.r_[a,t,a*dm]/q.sum(),q/q.sum(),atol=1.e-13)
            self.assertLess(lim.miss(poly,q,0.)[0],1.e-8)
            z['q_sc'] += .001
            z['q_mica'] -= .001
            self.assertGreater(ma.detail(m,x,z)['error'][0],1.e-5)

    def test_asymmetric_reallocation_and_edge(self):
        m = model('214_buffer')
        x = m.center[None].copy()
        y = m.positive_anchor[None].copy()
        opt = m.recover(x,y,np.zeros((1,3)))
        y[:,0] *= 1.005
        move = m.recover(x,y,np.zeros((1,3)))
        growth = [float((move['q_'+k]/opt['q_'+k])[0]) for k in mr.rd.ROUTES]
        self.assertGreater(growth[1],growth[0])
        self.assertGreater(growth[0],growth[2])
        y[:,0] *= 1.17
        z = m.recover(x,y,np.zeros((1,3)))
        self.assertLess(ma.detail(m,x,z)['floor'][0],0.)

    def test_portable_records(self):
        a = ms.validate(read(ms.OUT))
        v = lim.validate(read(lim.OUT))
        self.assertEqual(a['market']['events'],dict(both=6,higher=13,intersection=5))
        self.assertEqual(len(v['cases']),28)
        for case in v['cases'].values():
            self.assertGreaterEqual(case['main']['fixed']['missed'],15)
            self.assertGreaterEqual(case['main']['annual_free_input']['missed'],8)
        bad = deepcopy(v)
        bad['cases']['same_all']['main']['annual_free_input']['missed'] = 29
        with self.assertRaises(ValueError):
            lim.validate(bad)

    def test_residual_scaling(self):
        e = mr.engine('214_buffer')
        jet = e.Jets()
        jet.extend()
        m = jet.policy
        e.prepare(m)
        mod = ma.driver()
        f = mod.oi.op.au.rat.Frozen(m,False)
        x = m.base[None]+np.pad(m.eps*.01,((0,0),(0,m.ns-4)))
        a = list(mod.au.replay().au.audit(m,x,f))
        self.assertGreater(max(t['peak'] for t in a),ma.PLAN['limit'])
        self.assertLess(max(t['raw']['six_cells_next'] for t in a),1.e-12)
        self.assertTrue(all(np.isfinite(t['peak']) and t['floor']>0 for t in a))
