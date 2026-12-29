"""Synthetic scope, sign and extremum checks for #933."""
from fractions import Fraction as F
import unittest

from scripts.lc_evidence import dispatch_clock_scope as s


class Scope(unittest.TestCase):
    stock = [(100,200),(128,200),(100,200)]

    def test_no_equal_or_common_slope_on_reversal(self):
        for width in s.RADII:
            for sign in (-1,0,1):
                self.assertFalse(s.screen(self.stock,(200,300),width,'fixed',sign))
                self.assertTrue(s.screen(self.stock,(200,300),width,'free',sign))

    def test_middle_is_shared_only_for_the_equal_test(self):
        # Single legs can each use a separate middle point. The outside pair cannot.
        stock = [(100,0),(101,0),(102,0)]
        self.assertFalse(s.screen(stock,(1,1),F(1,2),'two',0))
        self.assertTrue(s.screen(stock,(1,1),F(1,2),'two',1))

    def test_direction_and_zero_tie(self):
        for sign in (-1,0,1):
            stock = [(100+i*10*sign,0) for i in range(3)]
            self.assertTrue(s.screen(stock,(10,10),F(1,2),'two',sign))
            if sign:
                self.assertFalse(s.screen(stock,(10,10),F(1,2),'two',-sign))
            else:
                for side in (-1,1):
                    self.assertTrue(s.screen(stock,(10,10),F(1,2),'two',side))

    def test_share_and_transfer_are_not_additive(self):
        width = F(2)
        levels,b,g = s.reverse(self.stock,width)
        self.assertEqual((b,g),(20,F(419,25)))
        result = s.bound(self.stock,(200,300),width)
        self.assertEqual(result['equal'],(F(20,198),b+g))
        # Ratio endpoint increases when September use is relatively larger.
        ratio = F(202,298)
        share = (b+ratio*g)/(levels[3]*(1+s.A*ratio))
        self.assertEqual(result['separate'],(share,b+F(198,302)*g))
        self.assertTrue(all(x<y for x,y in zip(result['separate'],result['equal'])))

    def test_reverse_use_order_and_unequal_survival(self):
        for use in ((100,100),(300,100),(100,300)):
            narrow,wide = [s.bound(self.stock,use,q) for q in s.RADII]
            for key in narrow:
                self.assertTrue(all(j>=k for j,k in zip(narrow[key],wide[key])))
        with self.assertRaises(ValueError):
            s.bound([(100,100),(100,100),(100,100)],(50,50),F(2))
        with self.assertRaises(ValueError):
            s.bound(self.stock,(2,2),F(2))

    def test_incorrect_timing_and_reversal(self):
        doc = s.read(s.PUBLIC)['summary']
        s.validate(doc)
        with self.assertRaises(ValueError):
            s.validate(dict(doc,current=1))
        doc['margins_floor_bp_t']['2']['separate'][0] = 10001
        with self.assertRaises(ValueError):
            s.validate(doc)


if __name__=='__main__':
    unittest.main()
