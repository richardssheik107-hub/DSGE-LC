"""Portable checks on the local RE design, temporal aggregation and window inequality."""
from datetime import date
from itertools import product
import unittest
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from scripts.lc_evidence import lead_test_windows as w
from scripts.lc_evidence.record import read

b,c,m,s,sim=w.b,w.c,w.m,w.s,w.sim


class LeadChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS owns a process-wide thread pool. Keep its explicit one-thread
        # jobs independent of other tests that initialize it with defaults.
        cls.solver = ProcessPoolExecutor(1, mp_context=get_context('spawn'))
        cls.addClassCleanup(cls.solver.shutdown)

    def test_receipts(self):
        a,d,e,f=(x.validate(read(x.OUT)) for x in (b,sim,c,w))
        self.assertEqual(len(list(s.cases())),624)
        self.assertEqual(a['index'],d['index'])
        self.assertFalse(a['invalid'] or d['failures'] or a['reported_failures'])
        self.assertEqual([x['tag'] for x in f['simulation']],[x['tag'] for x in d['stats']])
        self.assertTrue(all(x['incomplete']==0 for x in a['certificates']))
        self.assertEqual([e[k]['target'] for k in ['early','late']],a['empirical'])
        self.assertEqual(a['empirical'],d['targets'])
        for z in a['certificates']:
            if z['n']==14:
                self.assertGreaterEqual(z['lower'],f['market']['primary']['min_error']-1e-6)
        self.assertAlmostEqual(f['market']['primary']['quantity_ratio'],
                               (a['empirical'][1]['sd'][1]/a['empirical'][0]['sd'][1])**2)

    def test_bad_receipt(self):
        r=read(b.OUT)
        r['summary']['examples'][0]['early_flexible']+=1e-3
        with self.assertRaises(ValueError):
            b.validate(r)
        r=read(w.OUT)
        r['summary']['simulation'][0]['both']=-1
        with self.assertRaises(ValueError):
            w.validate(r)

    def test_active_announcement_policy(self):
        case=next(q for q in s.cases() if q['schedule']=='notice3')
        h,r=s.solve(case)
        self.assertEqual(r['queue'],3)
        self.assertLess(r['qz'],1e-8)
        np.testing.assert_allclose(h[:-1,:,2],h[1:,:,0],atol=1e-10)
        self.assertTrue(np.max(abs(h[:3,0,0]))>1e-8)
        self.assertLess(m.basis_expected(m.stacked(h))['pricing'],1e-10)

    def test_traces(self):
        # Separately check lag directions and dynamic correlation signs.
        x=np.array([1.,0.,-1.,0.,0.,0.])
        y=np.roll(x,1)
        z=m.shape(m.vector(x,y))
        self.assertAlmostEqual(z[5],1.)
        self.assertAlmostEqual(z[6],-.5)
        v=m.lag_check(x,y)
        self.assertAlmostEqual(v['lag'],v['spread']+v['residual'])
        path=np.vstack([np.zeros(2),np.cumsum(np.stack([x,y],axis=1),axis=0)])
        np.testing.assert_allclose(sim.metrics(path[None])[0],z[2:],atol=1e-12)

    def test_cone_relaxation(self):
        cross=np.zeros((3,3))
        cross[1,0]=cross[0,1]=.5
        a=np.stack([np.eye(3),np.eye(3),cross])
        y=np.array([1.,1.,.5])
        self.assertAlmostEqual(self.solver.submit(b.cone,a,y,False).result()['lower'],.5,places=7)
        r=self.solver.submit(b.cone,a,y,True).result()
        self.assertLess(r['upper'],1e-5)
        self.assertGreaterEqual(np.linalg.eigvalsh(r['covariance']).min(),-1e-9)

    def test_all_calendar_extrema(self):
        groups=[[date(2024,k,j) for j in (2,13,19,25)] for k in range(1,8)]
        for rule in (True,False):
            p,q,verts=c.operators(groups,rule)
            self.assertEqual(p.shape,(6,213))
            x=np.arange(p.shape[1],dtype=float)/100
            active=np.ones(len(x))
            i=[[(k-date(2024,1,1)).days for k in g] for g in groups]
            if rule:
                active*=0
                active[np.array(i)]=1.
            z=np.cumsum(active*x)
            np.testing.assert_allclose(p@x,c.centered(np.diff(z[i].mean(axis=1))),atol=1e-11)
            np.testing.assert_allclose(p,q['quotes'])
            lower,upper=c.fractional(verts,np.array([0,1,1]))
            point=c.cross(p,q['daily'])
            self.assertLess(lower,point[1:].sum()/point[0])
            self.assertGreater(upper,point[1:].sum()/point[0])

    def test_support_enumeration(self):
        rng=np.random.default_rng(2026122051)
        pts=rng.normal(size=(5,3,3))
        pts[:,0]=np.exp(pts[:,0])
        allpoints=np.array([sum(v) for v in product(*(x.T for x in pts))])
        goal=np.array([0.,1.,-1.])
        expected=allpoints@goal/allpoints[:,0]
        np.testing.assert_allclose(c.fractional(pts,goal),
                                   [expected.min(),expected.max()],atol=1e-12)
        t=self.solver.submit(c.witness,np.eye(3),np.array([1.,-.2,.7])).result()
        self.assertAlmostEqual(t['lower'],.2)

    def test_ratio_bound(self):
        rng=np.random.default_rng(2026122052)
        a=rng.normal(size=(100,2))
        b0=rng.normal(size=(110,2))
        b0[:,1]+=3*b0[:,0]
        result=w.compare(a,b0)
        A,B=np.cov(a.T),np.cov(b0.T)
        t=np.linspace(0,np.pi,20001)
        v=np.stack([np.cos(t),np.sin(t)])
        k=99/109
        diag=lambda M:abs(v).T@np.sqrt(np.diag(M))
        z=np.sum(v*((k*A-B)@v),axis=0)/(k*diag(A)**2+diag(B)**2)
        self.assertAlmostEqual(result['min_error'],max(0.,z.max()),places=6)

    def test_shifted_covariance(self):
        rng=np.random.default_rng(2026122053)
        h=rng.normal(size=(69,4,2))/100
        z=w.inherit(m.stacked(h))
        self.assertAlmostEqual(z['ratio'],32/33*(1+z['prehistory']+z['last']))
        x=m.stacked(h)
        x[40,40,0,0]+=1.
        with self.assertRaises(ValueError):
            w.inherit(x)


if __name__=='__main__':
    unittest.main()
