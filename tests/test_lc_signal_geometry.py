"""Checks for the conditional-projection diagnostic. Synthetic arrays only."""
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import signal_geometry as sg


class SignalGeometryTests(unittest.TestCase):
    def test_record(self):
        info = sg.validate(sg.read(sg.OUT))
        self.assertEqual([k['observed']['n'] for k in info['windows'].values()],[28,27,26])
        for row in info['windows'].values():
            self.assertEqual(row['projected']['index'],261)
            self.assertAlmostEqual(row['projected']['maximum'],row['separated'],places=9)
            self.assertLess(row['loose']['maximum'],.058)
            self.assertTrue(min(row['observed'][k] for k in ('release_floor','book_floor'))>.10)
            note = row['anomaly']
            self.assertEqual(note['index'],973)
            self.assertGreater(note['old']['contrast'],36.)
            self.assertLess(note['variance_ratio'],.006)
            self.assertLess(note['reprojected']['contrast'],0.)

    def test_calendar_without_time_compression(self):
        t = np.array([1,3,4,6])
        A,B = sg.metric(t,7)
        q = np.array([3.,2.,5.,-2.,-.5,1.,.7])
        Z = np.zeros((4,7))
        for i,date in enumerate(t):
            Z[i,:date+1] = q[:date+1][::-1]
        self.assertAlmostEqual(q@B@q,(Z**2).sum())
        self.assertAlmostEqual(q@A@q,((Z-Z.mean(0))**2).sum())

    def test_uncorrelated_but_forecastable_hidden_signal(self):
        u,v = np.array(list(product((-1.,1.),repeat=2))).T
        h = u*v
        self.assertEqual(h@u,0.)
        self.assertEqual(h@v,0.)
        # The two observed components jointly reveal h.
        actual = u-.95*h
        projection = np.array([np.mean(actual[(u==a)&(v==b)]) for a,b in zip(u,v)])
        np.testing.assert_array_equal(actual,projection)
        self.assertGreater((projection/2)@(actual-projection/2),0.)

    def test_rank_one_counterexample(self):
        # Both observed and hidden current shocks are +1 times a common factor.
        q = np.array([[1.,-.95,0.],[0.,.01,0.],[0.,0.,1.]])
        A,B = sg.metric(np.arange(3),3)
        k = np.array([1.,1.,0.])
        old = sg.forecast(q,.8,np.array([.5,0.,0.]))@k
        new = sg.forecast(q,.8,.5)@k
        self.assertGreater(sg.ratio_parts(q@k,old,A,B)['raw'],1.)
        self.assertLess(sg.ratio_parts(q@k,new,A,B)['raw'],0.)

    def test_general_covariance_bound(self):
        rng = np.random.default_rng(581)
        A,_ = sg.metric(np.array([2,3,5,6,7]),8)
        q = rng.normal(size=(8,3))
        gamma,mu = .65,.5
        visible = np.array([True,False,False])
        first,outer = sg.envelope(q,gamma,mu,visible,A)
        self.assertLessEqual(first[0],outer[0]+1.e-10)
        # Every observed-plus-hidden positive mixture is below the ray bound.
        num,den = 0.,0.
        for alpha in (.5,0.):
            B,D = sg.geometry(q,sg.forecast(q,gamma,alpha),A)
            Z = rng.normal(size=(3,3))
            if alpha==0.:
                Z[0,:] = 0.
            cov = Z@Z.T
            num += np.trace(cov@D)
            den += np.trace(cov@B)
        self.assertLessEqual(num/den,first[0]+1.e-12)

    def test_interval_bound(self):
        l = np.array([.20,-.15,.10])
        h = np.array([.22,-.12,.12])
        a = np.array([.04,-.08,.05])
        b = np.array([.08,-.06,.06])
        bound = sg.robust(l,h,a,b)
        for f in np.array(list(product(*zip(l,h)))):
            for q in np.array(list(product(*zip(a,b)))):
                self.assertGreaterEqual(-2*(f@(q-f))/np.sum((q-q.mean())**2),bound-1.e-10)

    def test_tampering(self):
        z = sg.read(sg.OUT)
        z['windows']['all']['anomaly']['reprojected']['raw'] = .01
        with self.assertRaises(ValueError):
            sg.validate(z)


if __name__=='__main__':
    unittest.main()
