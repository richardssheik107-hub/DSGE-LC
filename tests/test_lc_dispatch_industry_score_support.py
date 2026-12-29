import itertools
import unittest
import numpy as np
from scripts.lc_evidence.dispatch_industry_score_support import extremes,count,scores


class Calendar(unittest.TestCase):
    def test_score(self):
        x = np.array([[0.,0.,0.,0.],[3.,4.,0.,0.]])
        np.testing.assert_allclose(scores(x,np.array([.5,.5]),x),
                                   [[1.25,.75,1.,0.,0.]]*2)

    def test_shared(self):
        rng = np.random.default_rng(1777)
        v = [rng.normal(size=n) for n in (64,512,64,512)]
        def one(z):
            a,b,c,d,e = z
            return v[0][a*8+b]+v[1][a*64+b*8+c]+v[2][c*8+d]+v[3][c*64+d*8+e]
        values = np.array([one(z) for z in itertools.product(range(8),repeat=5)])
        lo,hi = extremes(v)
        np.testing.assert_allclose([lo,hi],[values.min(),values.max()])
        for cut in (-5.,-1.,0.,1.,5.):
            self.assertEqual(count(v,cut,lo,hi),[int((values>=cut).sum())]*2)

    def test_guards(self):
        v = [np.zeros(64)]*2
        self.assertEqual(count(v,0.,0.,0.),[0,512])
        self.assertEqual(count(v,1.,0.,0.),[0,0])
        self.assertEqual(count(v,-1.,0.,0.),[512,512])
