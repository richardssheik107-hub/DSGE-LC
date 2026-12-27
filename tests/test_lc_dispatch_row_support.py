import unittest
import numpy as np
from scripts.lc_evidence import dispatch_row_support as rows


class SharedSupportTest(unittest.TestCase):
    def test_individually_possible_but_no_shared_weights(self):
        x=np.tile([[1.,0.,0.,0.],[0.,1.,0.,0.]],(8,1))
        proof=rows.interval(x)
        self.assertEqual(proof['lines']['stage'],'compatible')
        self.assertEqual(proof['bond']['stage'],'compatible')
        self.assertEqual(proof['joint']['stage'],'excluded')
        self.assertAlmostEqual(proof['joint']['low'],.5)
        self.assertAlmostEqual(proof['joint']['high'],.5)

    def test_uniform_control_and_closed_threshold(self):
        x=np.tile([[1.,-2.,3.,-4.],[-1.,2.,-3.,4.]],(8,1))
        self.assertEqual(rows.interval(x)['joint']['stage'],'compatible')
        y=np.full_like(x,rows.EPS)
        self.assertEqual(rows.interval(y)['joint']['stage'],'compatible')
        self.assertEqual(rows.interval(np.nextafter(y,np.inf))['joint']['stage'],'excluded')
        with self.assertRaises(ValueError):
            rows.interval(y[:-1])
