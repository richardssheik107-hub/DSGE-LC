import unittest
import numpy as np
from scripts.lc_evidence import dispatch_defer_signal as signal


class SignalTest(unittest.TestCase):
    def test_equal_dates_not_equal_addresses(self):
        a=np.zeros((64,6))
        b=np.zeros((512,6))
        a[:,0]=a[:,1]=1.
        b[:,0]=b[:,1]=-1.
        r=signal.reduce([a]*21+[b])
        self.assertEqual(r['profitable'],512)
        self.assertAlmostEqual(r['probability'],1/22)
        self.assertEqual(r['by_demand'],[256,256])
        self.assertEqual(r['dates_any'],1)
        self.assertAlmostEqual(r['average'][0],20/22)
        with self.assertRaises(ValueError):
            signal.reduce([a]*22)

    def test_same_history_threshold_and_demand(self):
        s=np.zeros((64,6))
        s[:,0]=np.tile([-1.,-2.,0.,signal.TOL,1.,2.,0.,-signal.TOL],8)
        s[:,1]=s[:,0]
        r=signal.reduce([s]*21+[np.tile(s,(8,1))])
        self.assertEqual(r['profitable'],464)
        self.assertEqual(r['neutral'],928)
        self.assertEqual(r['opposite'],464)
        self.assertEqual(r['by_demand'],[464,0])
        self.assertEqual(r['gap_positive'],22)
        self.assertEqual(r['dates_all'],0)
        self.assertEqual(r['probability'],.25)
