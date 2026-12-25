import unittest
import numpy as np
from scripts.lc_evidence import live_cone as c, live_cone_check as ck


class Cone(unittest.TestCase):
    def test_correlated(self):
        # Two independent instruments move distinct quantities.
        # A correlation of one is attainable only with common innovations.
        x = np.eye(2)[:,None,:]
        y = np.ones((2,2))
        self.assertAlmostEqual(c.independent(x,y),np.sqrt(.5))
        lo,hi,*_ = c.bounds(x,y)
        self.assertLessEqual(lo,1e-8)
        self.assertLess(hi,1e-8)

    def test_separation(self):
        x = np.eye(2)[:,:,None]/np.sqrt(2)
        lo,hi,*_ = c.bounds(x,np.ones((2,2)))
        self.assertAlmostEqual(lo,np.sqrt(.5))
        self.assertAlmostEqual(hi,lo)

    def test_calendar(self):
        rng = np.random.default_rng(9234)
        z = dict(W=np.eye(4),M=rng.normal(size=(23,4)),T=np.eye(4)*.8)
        z['M'][:,3] = 0.
        for j in range(3):
            np.testing.assert_allclose(c.design(z,j,True),ck.recompute(z,j,True),atol=1e-13)

    def test_nearly_parallel(self):
        rng = np.random.default_rng(813)
        a = rng.normal(size=(3,40,2))
        b = a@np.array([[1.,1.],[0.,1e-5]])
        y = np.ones((3,3))
        d = [c.bounds(c.normed(q,y)[0],y) for q in (a,b)]
        self.assertAlmostEqual(d[0][0],d[1][0],places=7)
        self.assertAlmostEqual(d[0][1],d[1][1],places=7)

    def test_public(self):
        v = ck.validate(c.read(c.OUT))
        self.assertEqual(sum(x['count'] for x in v['groups']),1440)
