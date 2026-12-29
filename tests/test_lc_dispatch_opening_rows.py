from datetime import date
from fractions import Fraction as F
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_opening_rows as m


class OpeningRowsTests(unittest.TestCase):
    def test_two_endpoints_not_rectangle(self):
        a,b,g = m.segment([2.,1.],.5)
        self.assertEqual((a,b,g),((F(-1,4),1),(F(3,4),-1),F(1,2)))
        self.assertEqual(m.nearest(a,b,m.ZERO),(F(1,5),F(1,10)))
        x = m.single((F(2),F(1)),F(1,2),m.ZERO,(F(2),F(5)))
        self.assertFalse(x['member'])
        self.assertEqual(x['move'],[False,False])
        self.assertEqual(x['high'],[1.5,-5.])
        np.testing.assert_allclose(x['representative'],[.4,.5])

    def test_off_center_member_and_saturated_edge(self):
        row = (F(1),F(0))
        out = m.single(row,F(2),(F(1),F(-1)),(F(2),F(3)))
        self.assertTrue(out['member'])
        self.assertFalse(out['singleton'])
        self.assertFalse(out['exact'])
        self.assertEqual(out['representative'],[2.,0.])
        self.assertEqual(out['low'],[2.,-3.])
        self.assertEqual(out['high'],[2.,3.])
        with self.assertRaisesRegex(ValueError,'nonzero'):
            m.segment([0.,0.],1.)

    def test_corner_not_substituted_for_zeroing_other_row(self):
        jac = [[1.,0.],[1.,1.]]
        gap = [3.,-.25]
        item = dict(radii=[1.,1.],gap=gap,slope=jac,response=m.box.inspect(jac,gap,[1.,1.]))
        r = m.inspect(item)
        self.assertEqual(r['joint'],[1.,-1.])
        self.assertTrue(r['plan']['member'])
        self.assertNotEqual(r['plan']['representative'],r['quote_zero']['control'])
        self.assertFalse(r['quote']['member'])
        self.assertEqual(r['no_input']['control'],[0.,0.])

    def test_whole_segment_reversal(self):
        out = m.single((F(1),F(-1)),F(3),(F(-1),F(1,2)),(F(2),F(4)))
        self.assertEqual(out['reverse'],[True,True])
        self.assertEqual(out['flip'],[True,False])
        self.assertEqual(out['min_component_change'],[4.,6.])
        self.assertFalse(out['member'])

    def test_strict_cut_and_missing(self):
        early = date(2025,4,11)
        cut = date(2025,4,15)
        self.assertEqual(m.status([early],cut),'early')
        self.assertEqual(m.status([None,cut],cut),'late')
        self.assertEqual(m.status([None,early],cut),'unknown')

    def test_portable_gate(self):
        body = m.read(m.PUBLIC)
        m.verify(body)
        self.assertEqual(body['all']['quote']['member'],3)
        self.assertEqual(body['all']['plan']['member'],17)
        self.assertEqual(body['all']['joint_faces'],[0,2,20])
        self.assertEqual(body['pilot']['quote']['member'],0)
        body['all']['quote']['flip'][0] += 10
        with self.assertRaises(ValueError):
            m.verify(body)


if __name__=='__main__':
    unittest.main()
