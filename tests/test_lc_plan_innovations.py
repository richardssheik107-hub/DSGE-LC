import copy
import unittest

import numpy as np

from scripts.lc_evidence import plan_innovations as p


class PlanTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(239)
        h = rng.normal(size=(69,4,3))*.8**np.arange(69)[:,None,None]
        h[:,3] = 0
        h[:-1,:,2] = h[1:,:,1]
        self.h = h

    def test_months(self):
        x,l,y,f,u = p.expose(self.h)[0]
        self.assertTrue(np.array_equal(l[1:],x[:-1]))
        self.assertTrue((u*l==0).all())
        self.assertLess(np.max(abs(y-f-u)),1e-13)
        np.testing.assert_array_equal(u[-1,-1],self.h[0,:3,1])

    def test_timing(self):
        self.h[1,0,1] += .001
        with self.assertRaises(ValueError):
            p.expose(self.h)

    def test_covariance(self):
        x,l,y,f,u = p.expose(self.h)[0]
        # Direct enumeration of centered columns versus cross-products.
        s = p.moments(l,y,f,u)
        for i in range(3):
            a,b = p.center(l)[:,:,i],p.center(y)[:,:,i]
            v = p.center(u)[:,:,i]
            p.close((a*v).sum()/np.sqrt((a*a).sum()*(b*b).sum()),s['by_source'][2][i])
        rng = np.random.default_rng(738)
        for _ in range(64):
            z = rng.normal(size=(3,3))
            cov = z@z.T
            def dot(a,b):
                return np.trace(cov@p.gram(a,b))
            self.assertLessEqual(abs(dot(l,u))/np.sqrt(dot(l,l)*dot(y,y)),s['corr_ceiling']+1e-12)
            w = rng.uniform(size=u.shape)
            v = np.trace(p.gram(l,u*w))/np.sqrt(np.trace(p.gram(l,l))*np.trace(p.gram(y,y)))
            self.assertTrue(s['live_interval'][0]<=v<=s['live_interval'][1])

    def test_history(self):
        x,l,y,f,u = p.expose(self.h)[0]
        tape = np.random.default_rng(3).choice([-1.,1.],size=(64,p.END,3))
        r,a = p.bound_history(x,y,f,u,[1.,1.,1.],tape)
        self.assertEqual(r['n'],64)
        for i in range(64):
            ret,ds = [(h*tape[i]).sum(axis=(1,2)) for h in (x,y)]
            p.close(np.corrcoef(ret,ds)[0,1],a[i,0])

    def test_coverage(self):
        r = p.validate(p.read(p.OUT))
        self.assertEqual(len(r['cases']),186)
        z = copy.deepcopy(r)
        z['cases'][0]['now']['joint'][0] += 1
        with self.assertRaises(ValueError):
            p.validate(z)
        r['cases'].pop()
        with self.assertRaises(ValueError):
            p.validate(r)
