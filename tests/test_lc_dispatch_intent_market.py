import unittest
import numpy as np
from scripts.lc_evidence import dispatch_intent_market as d


class Plans(unittest.TestCase):
    def test_offset_is_not_truncated(self):
        x=np.arange(1.,5.)
        a=np.column_stack([x,-.5*x])
        b=d.error(a,0.*a,x,-x)
        self.assertEqual(b['contribution']['mean'],[3.75,-1.875])
        self.assertEqual(b['contribution']['stable'],[4,4])
        d.check(d.reported(b),4,2)
        b['contribution']['mean'][1]=0.
        with self.assertRaisesRegex(ValueError,'Signed'):
            d.check(b,4,2)

    def test_coverage_bridge(self):
        x=np.arange(1.,6.)
        a=np.column_stack((x,x,-x))
        y=np.column_stack([a,0.*x])
        z=np.column_stack([a,-x])
        b=d.error(y,z,x,-x)
        self.assertEqual(b['contribution']['mean'],[0.,0.,0.,11.])
        d.check(d.reported(b),5,4)

    def test_wrong_price_dates(self):
        y=np.ones((5,2))
        with self.assertRaisesRegex(ValueError,'Aligned'):
            d.error(y,y,y[:,0],y[:-1,0])
