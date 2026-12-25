import unittest
import numpy as np

from scripts.lc_evidence import emp_retained as dr

s = dr.spread
m = s.mc


class Spread(unittest.TestCase):
    def test_independent_covariance(self):
        g = np.random.default_rng(3215)
        a = g.normal(size=(6,22,10))
        sd = g.uniform(.01,1.,6)
        for b,score in zip(a,m.moments(a,sd),strict=True):
            x = np.array([np.diff(b[:,5]),np.diff(b[:,4]),np.diff(b[:,7]),b[1:,6]-b[1:,5],
                          np.diff(b[:,0]-b[:,3]),np.diff(b[:,1]-b[:,2])])/sd[:,None]
            same = np.cov(x)
            expected = [same[i,j] for i,j in m.e.PAIRS]
            expected.extend(np.cov(x[i,:-1],x[j,1:])[0,1] for i,j in m.e.LAG)
            np.testing.assert_allclose(score,expected,rtol=1.e-11,atol=1.e-11)

    def test_retained(self):
        v = s.validate(s.read(s.OUT))
        self.assertEqual(v[dr.REVISION],dr.digest(dr.__file__,lf=True))
        self.assertEqual(sum(r['failed'] for r in v['summary']),30)
        self.assertEqual(sum(r['at_or_below'] for r in v['summary']),0)

    def test_monte_carlo(self):
        v = m.validate(m.read(m.OUT))
        self.assertEqual(v['rows'],4440)
        self.assertFalse(v['significance_test'])
        self.assertEqual(max(r['high'] for r in v['summary'] if r['target']=='primary'),0)
        self.assertEqual(max(r['high'] for r in v['summary']),10)
        self.assertEqual(m.signs().shape,(1024,112,8))
