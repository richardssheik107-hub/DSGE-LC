import unittest
import numpy as np

from scripts.lc_evidence import cost_sample as s


class ShortSamples(unittest.TestCase):
    def test_calendar(self):
        a = np.random.default_rng(231).normal(size=(69,21,4))
        a[:,:,3] = 0
        v = s.signs()[:7]
        z = s.experiment(v.reshape(7,-1).astype(float),s.matrix(a))
        for i,tape in enumerate(v):
            y = np.array([sum(a[t-h]@tape[h] for h in range(t+1)) for t in range(64)])
            p,q,k = np.diff(y[36:,:][:,[0,1,15]],axis=0).T
            lag = np.diff(y[35:-1,0])
            self.assertAlmostEqual(z['now_Q'][i],np.corrcoef(p,q)[0,1])
            self.assertAlmostEqual(z['lag_Q'][i],np.corrcoef(lag,q)[0,1])
            self.assertAlmostEqual(z['P'][i],p.std()/q.std())
            self.assertAlmostEqual(z['auto'][i],np.cov(p,lag)[0,1]/q.var(ddof=1))
            self.assertAlmostEqual(z['Q_sd'][i],q.std(ddof=1))
            self.assertAlmostEqual(z['K'][i],k.std()/q.std())

    def test_no_different_design_per_statistic(self):
        t,lim = s.review.targets()
        a = {k:np.full(2,x[0]) for k,x in t.items()}
        a['now_Q'][0] = -.1
        a['auto'][1] = -.05
        hits = s.gates(a,t,lim)
        self.assertTrue(hits[1].any() and hits[2].any())
        self.assertFalse(np.any(hits[3:]))
        a['now_Q'][0] = .7
        self.assertTrue(s.gates(a,t,lim)[5][0])

    def test_null_and_mc_bound(self):
        with self.assertRaises(ValueError):
            s.metrics(*[np.zeros((5,27))]*4)
        self.assertAlmostEqual(s.upper(0,8192),1-.05**(1/8192),13)
        self.assertEqual(s.upper(8192,8192),1.)
        self.assertGreater(s.upper(2,8192),s.upper(1,8192))

    def test_summary(self):
        v = s.validate(s.read(s.OUT))
        self.assertEqual(v['attempted'],3456)
        self.assertEqual(list(v['rules']),s.review.PLAN['rules'])
        self.assertLessEqual(v['max_per_design']['capacity'],v['oracle']['8192']['capacity'])
