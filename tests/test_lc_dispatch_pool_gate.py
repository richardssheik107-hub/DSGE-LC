import unittest
import numpy as np

from scripts.lc_evidence import dispatch_pool_summary as review


g = review.gate


def inputs():
    L = np.linspace(.01,.3,72)
    n,h,s,c = .60,1.5,.15,.10
    flex = s/c*L
    omega = np.full_like(L,.50)
    p = dict(n=n,h=h,s=s,t0=np.log(1.-omega)/h,
             resource=np.log(omega)/h+np.log(1.8)+n*np.log(n)+c*np.log(L),
             P=np.linspace(.5,1.,72),al=2.,k=4.,star=.07,per=np.full_like(L,.1),
             base=np.full_like(L,.05),lo=np.full_like(L,.15),hi=np.full_like(L,.50),
             flex=flex)
    return p,L,s,c


class PoolGate(unittest.TestCase):
    def test_shares_and_charge(self):
        p,L,s,c = inputs()
        q = g.transform(p,s,c,L)
        u = g.ces.net(p,p['flex'],p['lo'],p['hi'])
        y = g.ces.net(q,q['flex'],q['lo'],q['hi'])
        np.testing.assert_allclose(u,y,rtol=1.e-11,atol=1.e-12)
        np.testing.assert_allclose(p['flex']-p['star'],q['flex']-q['star'])

    def test_corner_and_interior(self):
        p,L,s,c = inputs()
        q = g.transform(p,s,c,L)
        low,required,width = g.inverse(q,L)
        self.assertTrue(required.any() and not required.all())
        self.assertFalse(low[~required].any())
        def balance(f):
            return g.ces.net(q,f+L,p['lo'],p['hi'])+g.T
        self.assertTrue((balance(low)[required]<0.).all())
        self.assertTrue((balance(low+1.e-7)>0.).all())
        self.assertTrue((balance(low+.02)>balance(low)).all())
        self.assertLess(width.max(),1.e-9)

    def test_reject_invalid_technology(self):
        p,L,s,c = inputs()
        with self.assertRaises(ValueError):
            g.transform(p,s,c,-L)
        with self.assertRaises(ValueError):
            g.transform(p,s,.35,L)

    def test_distinguish_overlap_and_gain(self):
        self.assertEqual(review.count([(True,False,True),(True,True,False),(False,True,True),
                                       (False,True,False)]),[4,2,3,1,1,2,1,1])
        self.assertEqual(review.count([]),[0]*8)


if __name__=='__main__':
    unittest.main()
