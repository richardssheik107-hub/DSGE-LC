import copy
import unittest

import numpy as np

from scripts.lc_evidence import operating_moments as m, operating_sample as s
from scripts.lc_evidence.record import read


class CommonMomentTests(unittest.TestCase):
    def test_primal_dual_with_intermediate_atom(self):
        # True optimum is 1/2, achieved by mixing the extremes.
        G = np.array([[[[0,0,0],[0,1,0],[0,0,1]],np.diag([1,0,0])]],dtype=float)
        for eq in (0,1,2):
            r = m.cuts(G,eq)
            m.verify(r,G,eq)
            self.assertAlmostEqual(r['lower'],.5)
            self.assertAlmostEqual(r['upper'],.5)

    def test_covariance_can_satisfy_the_sign_bounds(self):
        G = np.array([[np.diag([2.,-1,-1]),-np.eye(3)]])
        r = m.cuts(G,1)
        m.verify(r,G,1)
        self.assertLess(r['upper'],1e-8)
        v = copy.deepcopy(r)
        v['certificate'] = [0,-1]
        with self.assertRaises(ValueError):
            m.verify(v,G,1)

    def test_whitening_preserves_ratio(self):
        rng = np.random.default_rng(1905)
        X = rng.normal(size=(12,3))
        Y = rng.normal(size=(14,3))
        B,G = X.T@X,Y.T@Y
        W = m.whiten(B)
        V = rng.normal(size=(3,3))
        C = V.T@V
        T = np.linalg.inv(W)
        d = T@C@T/np.trace(B@C)
        self.assertAlmostEqual(np.trace(d),1.)
        self.assertAlmostEqual(np.trace(W@G@W@d),np.trace(G@C)/np.trace(B@C))

    def test_sample_centering_and_dates(self):
        rng = np.random.default_rng(77)
        points = rng.normal(size=(8,4,28))
        mask = np.ones(28,dtype=bool)
        mask[[5,6]] = False
        t = dict(cq=.42,p=1.3,l=1.3,cl=.41,cf=.36,lag_miss=.26)
        tests,d = s.scores(points,mask,t)
        self.assertEqual(len(tests),9)
        for i,f in enumerate(points):
            p,l,q,u = f[:,mask]
            D = np.cov(l,u)[0,1]/np.var(q,ddof=1)
            self.assertAlmostEqual(d[i],D)
            self.assertEqual(tests[0][i],np.corrcoef(p,q)[0,1]>=.42/1.3)
            self.assertEqual(tests[3][i],np.cov(p,q-u)[0,1]/np.std(p,ddof=1)/
                             np.std(q,ddof=1)>=.36/1.3)

    def test_portable_comparison(self):
        a,b = m.validate(read(m.OUT)),s.validate(read(s.OUT))
        self.assertEqual(len(a['included']),288)
        for tag,r in b['windows'].items():
            self.assertGreater(r['relax']['drop_both_variances']['plus_plan']['lower'],.02)
            self.assertLess(r['relax']['drop_both_variances']['price']['upper'],1e-5)
        full = b['windows']['all']
        self.assertEqual(full['counts']['five'][2],6)
        self.assertEqual(full['nonzero']['five'],7)
        self.assertEqual(full['counts']['five_K'][2],3)
        self.assertEqual(full['counts']['five_B'][2],0)
        bad = copy.deepcopy(b)
        bad['windows']['all']['counts']['five'][2] = b['n']
        with self.assertRaises(ValueError):
            s.validate(bad)
