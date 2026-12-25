import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_joint_news_report as s


class JointNews(unittest.TestCase):
    def test_projection(self):
        y = np.array([[1.,-2.],[1.,2.],[-2.,4.],[2.,4.]])
        lo = np.zeros_like(y)
        hi = 2.*np.ones_like(y)
        hi[3] = lo[3]
        w,p = s.project(y,lo,hi)
        np.testing.assert_allclose(w,[.2,.6,0.,.5])
        np.testing.assert_allclose(p,w[:,None]*hi)
        v,_ = s.bounds(y,lo,hi)
        self.assertLess(v['separate'],v['bound'])
        self.assertLess(v['bound'],v['mid'])
        reverse,other = s.project(y,hi,lo)
        np.testing.assert_allclose(other,p)
        np.testing.assert_allclose(reverse,1.-w)
        f = np.array([1e-3,100.])
        np.testing.assert_allclose(s.project(y*f,lo*f,hi*f)[0],w)

    def test_all_siblings(self):
        z = np.arange(5*8*4,dtype=float).reshape(5,8,4)
        y = z[:,4:].mean(1)
        lo,hi,r = s.pairs(z)
        np.testing.assert_allclose(hi-lo,16.)
        self.assertEqual(r['both'],20)
        outcome,w = s.evaluate(y,z,y[:,1])
        np.testing.assert_allclose(w,1.)
        self.assertEqual(outcome['joint']['bound'],0.)
        self.assertEqual(s.directional(y,z,[1]*5)['equal'],[5]*5)
        self.assertIsNone(s.directional(y,z,[1,0,1,1,-1]))
        z[2,7,2] = np.nan
        self.assertEqual(s.evaluate(y,z,y[:,1]),(None,None))
        self.assertIsNone(s.directional(y,z,[1]*5))

    def test_certificate(self):
        d = s.validate(s.read(s.a.OUT))
        for key in ('twin_branches','checked'):
            broken = deepcopy(d)
            broken['cases'][0]['stats'][key] += 1
            with self.assertRaises(ValueError):
                s.validate(broken)
