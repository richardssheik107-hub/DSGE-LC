import itertools
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_reach as r


class RealizationBounds(unittest.TestCase):
    def test_missing_middle_and_delayed(self):
        rng = np.random.default_rng(20261229)
        values = [rng.normal(size=k) for k in [4,8,4,8]]
        dates = [1,2,4,5]
        val,ix = r.calendar_max(values,dates,2)
        def f(s):
            return sum(a[(4*s[d-1] if len(a)==8 else 0)+2*s[d]+s[d+1]]
                       for a,d in zip(values,dates,strict=True))
        brute = max(map(f,itertools.product(range(2),repeat=7)))
        self.assertAlmostEqual(val,brute)
        self.assertAlmostEqual(val,sum(x[i] for x,i in zip(values,ix,strict=True)))

    def test_single_invariant(self):
        x = [np.ones(64)*3, np.ones(64)*3]
        s,_,_ = r.variation(x,[3,4])
        self.assertEqual((s['witness_sd'],s['upper']),(0.,3.))

    def test_cannot_price_against_self(self):
        a = np.array([[[2.,4.],[3.,7.]]])
        b = np.array([[[20.,5.],[6.,8.]]])
        lo,hi = r.price_range(a,b)
        np.testing.assert_allclose(lo[0,0],np.log([2/6,4/8]))
        np.testing.assert_allclose(hi[0,0],np.log([20/3,1.]))
        np.testing.assert_allclose(hi[0,1],np.log([3.,2.]))

    def test_nearest_legs_require_same_outcome(self):
        x = np.tile([[0.,.03],[.03,0.]],(32,1))
        ans,_ = r.simultaneous([x],np.zeros((1,2)),[0])
        self.assertEqual(ans['miss'],1)
        self.assertAlmostEqual(ans['joint_rms_min'],.02/np.sqrt(2))
        self.assertAlmostEqual(r.hull_limits(x,x,np.zeros(2)).min(),.01)

    def test_forced_successor_conflict(self):
        a,b = np.full((8,8),-1.),np.full((8,8),-1.)
        a[:,0],b[1,:] = 0.,0.
        self.assertEqual(r.calendar_max([a.ravel(),b.ravel()],[1,2])[0],-1.)
        self.assertEqual(r.calendar_max([a.ravel(),b.ravel()],[1,3])[0],0.)

    def test_counts(self):
        d = r.deletions(np.zeros(5),np.arange(5.),2)
        self.assertEqual((d['cases'],d['excluded']),(10,10))
