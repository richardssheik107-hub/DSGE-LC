import unittest

import numpy as np

from scripts.lc_evidence import dispatch_clock_prices as p


class TestPriceClock(unittest.TestCase):
    @staticmethod
    def edge(a,b,c,d):
        return np.array([[a],[b],[c],[d]],float)

    def test_positive_only(self):
        # The lower line would touch the observed upper price only at zero.
        lo,hi,ok = p.interval(self.edge(1,1,2,1),[(1,1),(1,1)])
        self.assertFalse(ok[0])
        self.assertEqual(hi[0],0.)

    def test_shared_middle(self):
        a = self.edge(1.,.1,1.2,.1)
        b = self.edge(.5,0.,.5,0.)
        c = self.edge(1.,1.,1.,1.)
        # Exact first price and a broad middle. Independently bounded reciprocal.
        left = (a,[(1.,1.),(1.,1.5)])
        right = (c,[(1.,1.5),(1.1,1.1)])
        self.assertFalse(p.disjoint([left,right]))
        right = (b,[(1.,1.5),(.75,.75)])
        # With nonnegative slope on the left, the high endpoint can still work.
        self.assertFalse(p.disjoint([left,right]))

    def test_adjacent_contradiction(self):
        a = (self.edge(1.,.1,1.2,0.),[(1.,1.),(1.,1.6)])
        b = (self.edge(.5,0.,.5,0.),[(1.,1.6),(.75,.75)])
        gap = p.shared(a,b)
        self.assertEqual(gap['pairs'],1)
        self.assertAlmostEqual(gap['log_gap'],np.log(1.5/1.2))
        self.assertTrue(p.disjoint([a,b]))
        with self.assertRaises(ValueError):
            p.shared(a,(b[0],[(1.,1.7),(.75,.75)]))

    def test_reciprocal_and_unit(self):
        lo,hi,ok = p.interval(self.edge(1.,1.,1.,1.),[(1.,2.),(3.,4.)])
        self.assertTrue(ok[0])
        self.assertEqual((lo[0],hi[0]),(1.,3.))

    def test_payment_bounds(self):
        one = np.ones(2)
        row = dict(path=(one,one,one,one,one,one,one,one,0.*one),production=(1.,.02),
                   use=(4.,4.),Q=one)
        a,b = (p.lines(row,'print_outer',v,.01) for v in (False,True))
        self.assertTrue(np.all(a[:2]>=b[:2]) and np.all(a[2:]<=b[2:]))
        self.assertEqual(p.lines(row,'print_outer',True,0.,2).shape,(4,4))


if __name__=='__main__':
    unittest.main()

