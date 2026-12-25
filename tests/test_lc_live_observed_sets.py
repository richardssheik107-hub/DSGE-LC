import unittest
import numpy as np
from scripts.lc_evidence import live_observed_sets as a


class ObservationSet(unittest.TestCase):
    def test_aggregate(self):
        r = a.validate(a.read(a.OUT))
        self.assertEqual(r['checks'],1452)
        final = r['cases']['all']['results']['rights']
        for key in a.DROP:
            self.assertLessEqual(final[key]['early']['outside'],final['complete']['early']['outside'])

    def test_separation_and_mixture(self):
        data = np.array([[0.,0.],[1.,1.]])
        r = a.fit(data,np.array([.8,.1]),np.array([.9,.2]))
        self.assertAlmostEqual(r['lower'],.3)
        self.assertAlmostEqual(r['upper'],.3)
        self.assertEqual(r['axes'],[0.,0.])
        relaxed = a.fit(data,np.array([.2,.1]),np.array([.9,.2]))
        self.assertLessEqual(relaxed['upper'],a.T)

    def test_point(self):
        data = np.array([[0.,0.,0.],[1.,.5,1.],[0.,1.5,1.]])
        obs = np.array([1.,1.5,.5])
        self.assertAlmostEqual(a.fit(data,obs,obs)['lower'],a.e.lp.project(data,obs)['lower'])

    def test_shared_denominator(self):
        r = dict(prior=100,prior_half=4,planned=100,plan_half=1,reported=100,actual_half=2)
        data = np.zeros((4,8))
        data[:,3] = data[:,7] = .2
        wide = a.expanded(data,r,.05)
        self.assertAlmostEqual(wide[2][1][7],.2-np.log(99./104.))
        self.assertAlmostEqual(wide[2][0][7],np.log(98./101.))
        r['prior_half'] = 0
        boxes = a.expanded(np.zeros((4,8)),r,.05)
        self.assertAlmostEqual(boxes[2][0][7],np.log(98./101.))
        self.assertAlmostEqual(boxes[2][1][7],np.log(102./99.))
        self.assertAlmostEqual(boxes[2][1][1]+.05,boxes[3][1][1])
        self.assertEqual(boxes[2][1][7],boxes[3][1][7])
