import unittest
import numpy as np
from scripts.lc_evidence import dispatch_dated_scores as scores


class Responses(unittest.TestCase):
    def test_composition(self):
        self.assertEqual(scores.rows.FIELDS[6:], ('q','prev_q','toll','prev_orders','orders','physical',
                                                  'prev_physical','picked','flex','gate'))
        d=np.ones((8,16))
        d[:,7]=np.arange(1.,9.)
        y=d.copy()
        y[:,6]+=d[:,7]*.03
        y[:,8]+=d[:,7]*.01
        y[:,11]-=d[:,7]*.012
        y[:,12]+=d[:,7]*.005
        z=scores.response(d,y)
        self.assertAlmostEqual(z['own'],.02)
        self.assertAlmostEqual(z['change'],-.017)
        self.assertAlmostEqual(z['q'],.03)
        self.assertAlmostEqual(z['prev_q'],0.)

    def test_equal_months(self):
        f=scores.sets()
        self.assertEqual((f['q1'].sum(),f['rest'].sum()),(6,16))
        np.testing.assert_array_equal(f['shorter']*1+f['equal']+f['longer'],np.ones(22))
        self.assertTrue(f['longer'][scores.previous.DAYS.index('2025-05')])
