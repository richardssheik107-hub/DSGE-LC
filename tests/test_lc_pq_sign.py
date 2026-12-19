import unittest
from itertools import product
import numpy as np

from scripts.lc_evidence import (pq_routes as t,pq_grid as g,pq_certificate as c,
                                 pq_vintages as v,pq_account as a)
from scripts.lc_evidence.record import read


class PriceQuantity(unittest.TestCase):
    def test_calendar(self):
        x=np.array([10.,10.,40.,20.])
        np.testing.assert_allclose(t.meanlog(x)*np.diff(np.log(x)),np.diff(x))
        self.assertEqual(t.meanlog(x)[0],10.)
        with self.assertRaises(ValueError):
            t.meanlog(np.array([1.,0.]))

    def test_rounding(self):
        r=np.array([.5,.55,.60,.61])
        w=np.array([.3,.45,-.1])
        actual=[w@np.diff(np.log(r+np.array(m))) for m in product([-.005,.005],repeat=4)]
        np.testing.assert_allclose(t.rounded(w,r),[min(actual),max(actual)])

    def test_signal(self):
        x=np.array([1,1,3,5,6],float)
        y=np.array([2.,1,0,2,1])
        z=c.pair_rows(x,y).mean(axis=0)
        self.assertAlmostEqual(z[0],1.)
        self.assertAlmostEqual(z[2],np.corrcoef(x,y)[0,1])
        self.assertAlmostEqual(z[5],np.sum((x-x.mean())[:-1]*(y-y.mean())[1:])/(4*x.std(ddof=1)*y.std(ddof=1)))

    def test_cone(self):
        forms=np.array([np.eye(3),np.eye(3),.2*np.eye(3)])
        for name in ['independent','signs','free']:
            ok=c.lag.solve(forms,np.array([1.,1.,.2]),name)
            self.assertLess(ok['hi'],1e-8)
            bad=c.lag.solve(forms,np.array([1.,1.,-.2]),name)
            self.assertAlmostEqual(bad['lo_bound'],1/3,places=6)

    def test_covariances(self):
        rng=np.random.default_rng(34)
        y=rng.normal(size=(12,9,3))
        m=g.geometry(y*.25,y,.5)
        for key in ('rho','R','iid_limit','psd_limit','sign_limit'):
            self.assertAlmostEqual(m[key],1. if key=='rho' else .25)

    def test_conditional_and_realized(self):
        rng=np.random.default_rng(584)
        p,q=rng.standard_normal((2,32,9))
        slopes=np.zeros((32,9,5))
        slopes[:,:,0]=p
        h=rng.standard_normal((32,9,16,2))
        s,tab,raw=a.pieces(p,q,slopes,h,1e-12)
        for block in ('law','E09'):
            self.assertAlmostEqual(sum(r['ratio'] for r in tab if r['block']==block),s['pooled'])
        self.assertAlmostEqual(s['pooled'],sum(raw[:,0])/sum(raw[:,1]))

    def test_scope(self):
        d=a.validate(read(a.OUT))
        self.assertEqual(d['totals']['tail']['changes'],34)
        self.assertTrue(a.r.validate(read(a.r.OUT))['maximum']['E09']<1e-8)
        self.assertEqual(t.validate(read(t.OUT))['primary']['n'],34)
        self.assertEqual(v.validate(read(v.OUT))['series'][1]['months_without_primary'],25)
        self.assertEqual(g.validate(read(g.OUT))['solved'],18)
        self.assertEqual(c.validate(read(c.OUT))['tests'],216)
        self.assertEqual(len(c.lag.validate(read(c.lag.OUT))['ordinary']),36)
