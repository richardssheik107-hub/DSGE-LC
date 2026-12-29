"""Private-free checks on the two-transition E35 elimination."""
from fractions import Fraction as F
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_bond_bridge as b


class TestBondBridge(unittest.TestCase):
    def test_gamma_and_conditioning(self):
        c = np.array([2.,2.,2.,2.])
        u = np.ones((16,16,4))
        u[:,8:]=2.
        r = b.bound(c,u,1.,1.,b.GAMMA,np.full(16,1/16))
        self.assertEqual(r['moments'][0],[1.5,2.5,2.5,2.5])
        self.assertAlmostEqual(r['L'],2.5/(16*(1+1.e-8)))
        with self.assertRaises(ValueError):
            b.bound(c,u,1.,1.,(2,2,2,2),np.full(16,1/16))

    def test_credit_direction_and_slack(self):
        # At the floor q minus the pricing kernel may be positive. A negative gap fails.
        for scaled in (False,True):
            g = np.array([.2,-.2])
            v = b.live_credit.euler(np.zeros(2),g,1.,.99,scaled)
            self.assertTrue(np.array_equal(v,[0.,-.2]))
        for d,verdict in ((F(1,2),'not_excluded'),(F(3,2),'excluded')):
            a = [(F(1),F(1),d,F(1))]
            self.assertEqual(b.common(a,F(1),F(1))['status'],verdict)

    def test_hull_can_exclude_without_pair_dominance(self):
        points = [[F(1),F(1),F(99,100),F(9,10)],
                  [F(1),F(1),F(11,10),F(11,10)]]
        for i in range(4):
            for k in b.FREE:
                self.assertLessEqual(min(a[i]/a[k] for a in points),1)
        eps = F(1,10**8)
        lo,hi,L = b.envelopes(points,[F(1,2)]*2,F(1),eps)
        self.assertEqual(b.common(points,hi/lo,lo/hi)['status'],'excluded')
        z = b.robust_witness(points,F(1),eps,L,F(21,100))
        self.assertGreater(z['log_floor_1e9'],0)
        self.assertTrue(z['at_factor_positive'])

    def test_boundary_and_original_support(self):
        pts = [(F(1),F(1),F(1),F(1))]
        self.assertEqual(b.common(pts,F(1),F(1))['status'],'not_excluded')
        p = [F(1,16)]*16
        lo,hi,L = b.envelopes(16*pts,p,F(1),F(1,10**8))
        self.assertEqual(L*hi,F(1,16))
        self.assertLess(lo,1)
        with self.assertRaises(ValueError):
            b.envelopes(16*pts,p,F(1),F(1,20))

    def test_public(self):
        x = b.read(b.PUBLIC)
        self.assertEqual(b.verify(x)['screen'],'excluded')
        x['aggregate']['renewed']['address']=3
        x['aggregate_sha256']=b.canonical(x['aggregate'])
        with self.assertRaises(ValueError):
            b.verify(x)


if __name__=='__main__':
    unittest.main()
