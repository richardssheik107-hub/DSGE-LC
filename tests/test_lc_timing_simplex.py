import unittest

import numpy as np

from scripts.lc_evidence import timing_strength as st,three_month as th

ts = st.ts


class WeightCases(unittest.TestCase):
    def test_mixed_demand(self):
        rng = np.random.default_rng(33)
        a = rng.normal(size=(69,16,5))
        w = np.asarray([1.,2.,1.])
        sel = np.arange(53,68)
        h = ts.gram(a,sel)
        for mode in ['sum','energy']:
            G = ts.restrict(h,mode)
            q = w/(w.sum() if mode=='sum' else np.linalg.norm(w))
            tmp = np.dstack([a[:,:,:3]@q,a[:,:,3:]])
            ref = ts.ratios(np.trace(ts.gram(tmp,sel),axis1=1,axis2=2))
            np.testing.assert_allclose(ts.point(G,w),ref,atol=1.e-13)
        np.testing.assert_array_equal(w,[1.,2.,1.])

    def test_enclosure(self):
        rng = np.random.default_rng(17)
        a = rng.normal(size=(69,16,5))
        h = ts.gram(a,np.arange(53,68))
        for mode in st.PLAN['modes']:
            G = st.choices(h,mode)
            k = G.shape[-1]
            for i in range(40):
                u = rng.dirichlet(np.ones(k)*(.3 if i%2 else 100),size=k)
                bound = st.ceiling(u@G@u.T)
                for w in rng.dirichlet(np.ones(k),size=8)@u:
                    self.assertLessEqual(min(ts.ratios(w@G@w)),bound)
            rec = st.frontier(G)
            self.assertLessEqual(rec['upper']-rec['lower'],st.PLAN['precision'])

    def test_covered_regions(self):
        v = ts.validate(ts.read(ts.OUT))
        for mode,n in [('sum',5),('energy',0)]:
            s = [x['periods']['extended'][mode]['search']['result']
                 for rows in v['cases'].values() for x in rows['items']]
            self.assertEqual(s.count('possible'),n)
            self.assertEqual(s.count('excluded'),45-n)
        st.validate(st.read(st.OUT))

    def test_queue(self):
        for name,spec in th.CASES.items():
            m = th.Queued(spec)
            weights = np.asarray(th.WEIGHTS[spec['arrival']],float)
            weights /= weights.sum()
            rng = np.random.default_rng(375)
            ix = rng.integers(0,16,40)
            inp = m.primitive[0]*m.eps[ix,0]
            direct = np.convolve(inp,weights)[:len(ix)]
            # Test the compact queue against the independent moving average.
            x = m.center.copy()
            y = m.positive_anchor
            x[0] = m.now*inp[0]
            z = direct[0]
            for j,s in enumerate(ix[1:],1):
                self.assertAlmostEqual(x[0],z,places=12)
                self.assertAlmostEqual(x[0]-x[21],weights[0]*inp[j-1],places=12)
                new = m.successors(x[None],m.recover(x[None],y[None],np.zeros((1,2))))
                z = m.p.shock_persistence[0]*z+direct[j]
                x = new[0,s].copy()
                x[4:21] = m.center[4:21]
            self.assertAlmostEqual(x[0],z,places=12)
