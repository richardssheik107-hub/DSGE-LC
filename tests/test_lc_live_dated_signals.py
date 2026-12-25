import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_dated_signals as q


class DatedSignals(unittest.TestCase):
    def test_no_target_enters(self):
        z = np.zeros((2,19))
        z[:,0] = [-.05,.05]
        z[:,1] = [.05,-.05]
        z[:,2] = [.02,-.02]
        z[:,3] = z[:,2]
        def infer(method,g=.05,b=.02):
            x,n = q.infer(z,np.array([g]),np.array([b]),method,[.05,.025])
            return x[0],n[0]
        self.assertAlmostEqual(infer('none')[1],2.)
        self.assertGreater(infer('survey')[0][0],0.)
        self.assertLess(infer('physical_both')[0][0],0.)
        self.assertLess(infer('basis')[0][0],0.)
        np.testing.assert_allclose(infer('basis')[0],infer('basis',-.05)[0])
        np.testing.assert_allclose(infer('survey')[0],infer('survey',.05,-.02)[0])
        expected = infer('both')
        z[:,4:7] = np.arange(6).reshape(2,3)
        self.assertEqual(expected[1],infer('both')[1])
        np.testing.assert_allclose(expected[0][:4],infer('both')[0][:4])

    def test_sizes(self):
        r = deepcopy(q.validate(q.read(q.OUT)))
        r['cases']['free_6_4.csv']['scores']['survey']['initial']['ess_min'] = .1
        with self.assertRaises(ValueError):
            q.validate(r)
