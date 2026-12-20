import unittest
import numpy as np
from scripts.lc_evidence import announcement_gap as gap, announcement_sample as samp
from scripts.lc_evidence.record import read


class AnnouncementTests(unittest.TestCase):
    def test_projection_matches_batched_formula(self):
        rng = np.random.default_rng(1234)
        x = rng.normal(size=(36,3,17))
        ans = samp.gap_values(x)
        for i,(p,y,f) in enumerate(x):
            _,z,w,b = gap.nearest(p,y,f)
            d = np.linalg.norm(gap.center(f)-z)/np.linalg.norm(gap.center(y))
            self.assertLess(abs(ans[i]-d),5e-8)
            self.assertAlmostEqual(b/np.linalg.norm(gap.center(y)),d,places=6)
            self.assertLessEqual(np.linalg.norm(w),1+1.e-12)

    def test_inside_and_outside(self):
        p = np.array([1.,1,-1,-1])
        early = np.array([-1.,1,-1,1])
        last = p*early
        y = p+early+last
        for d,a in [(0,0),(.7,0),(1.,1.),(.58,.13)]:
            f = d*p+a*early
            if d==0:
                continue
            z = gap.nearest(p,y,f)
            np.testing.assert_allclose(z[1],f,atol=2.e-7)
            self.assertLess(z[3],1e-6)
        self.assertGreater(gap.nearest(p,y,.2*p+2*early)[3],.01)

    def test_sharp_print_bound_is_conservative(self):
        p = np.array([-1.,0.,1.,2.])
        q = np.array([.03,.02,.1,-.2])
        f = np.array([.1,-.1,.02,.05])
        epsilon = 1e-3
        r,_ = gap.measure(p,q,f,q-epsilon,q+epsilon,f-epsilon,f+epsilon)
        rng = np.random.default_rng(327)
        for _ in range(20):
            a = q+epsilon*rng.uniform(-1,1,4)
            b = f+epsilon*rng.uniform(-1,1,4)
            v,_ = gap.measure(p,a,b,a,a,b,b)
            self.assertGreaterEqual(v['residual']+1e-7,r['print_lower'])

    def test_published_scope(self):
        z = gap.validate(read(gap.OUT))['data']
        self.assertAlmostEqual(z['book']['all']['lag_price']['residual'],.24454,places=5)
        self.assertGreater(z['physical']['all']['lag_price']['print_lower'],.1)
        stats = samp.validate(read(samp.OUT))['windows']
        self.assertEqual(stats['month']['observed']['n'],26)
        self.assertEqual(stats['physical']['observed']['n'],18)
