import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_marginal as m


class Transport(unittest.TestCase):
    def test_ties(self):
        x = np.zeros((4,4))
        x[:,1] = np.arange(4.)
        y,w = m.couple(x,np.array([-3.,2.,1.]))
        self.assertEqual(len(y),12)
        np.testing.assert_allclose(w,1/12)
        np.testing.assert_allclose(w@y,x.mean(0),atol=1.e-13)

    def test_split(self):
        x = np.array([[1.,2.,3.,4.],[2.,3.,6.,1.],[1.,0.,0.,3.]])
        y,w = m.couple(x,np.array([-1.,1.]))
        self.assertEqual(len(y),4)
        self.assertAlmostEqual(w[y[:,2]==4.].sum(),.5)
        np.testing.assert_allclose(w@y,x.mean(0))

    def test_scores(self):
        x = np.eye(4)
        w = np.array([.1,.2,.3,.4])
        a = m.weighted(x,w,x[0],np.ones(4))
        ref = m.old.scores.metrics(np.repeat(x,[1,2,3,4],axis=0),x[0],np.ones(4))
        self.assertAlmostEqual(a['energy'],ref['energy'])
        self.assertAlmostEqual(a['crps_I'],ref['crps'][2])
