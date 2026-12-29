import unittest
from fractions import Fraction

from scripts.lc_evidence import dispatch_industry_stock_balance as z


def row(r,d,extra=0):
    return dict(refinery_t=r,downstream_t=d,subtotal_t=r+d+extra)


class StockBalance(unittest.TestCase):
    def compare(self,r,s):
        return z.move(r,s,z.bounds(r,'printed'),z.bounds(s,'printed'))

    def test_vertices(self):
        v = z.bounds(row(100,50,1),'printed')
        self.assertEqual(v['total'],(Fraction(301,2),Fraction(151)))
        self.assertEqual(v['share'],(Fraction(200,301),Fraction(201,301)))

    def test_transfer(self):
        v = self.compare(row(100,80),row(110,70))
        self.assertEqual((v['total'],v['share'],v['net_t'],v['share_t']),(0,1,0.,10.))

    def test_scale(self):
        v = self.compare(row(100,80),row(120,96))
        self.assertEqual((v['total'],v['share'],v['net_t'],v['share_t']),(1,0,20.,0.))

    def test_movement(self):
        v = self.compare(row(100,80),row(110,60))
        self.assertEqual((v['total'],v['share']),(-1,1))
        p = z.profile([v])
        self.assertEqual((p['reject_each'],p['rising_net_down'],p['opposite']),(1,1,1))

    def test_touching_not_rejected(self):
        self.assertEqual(z.sign((1,2),(2,3)),0)
        self.assertEqual(z.sign((1,2),(3,4)),1)
        self.assertEqual(z.sign((4,5),(2,3)),-1)

    def test_no_reset(self):
        boxes = [z.bounds(row(j,100),'printed')['total'] for j in range(100,103)]
        self.assertTrue(all(z.sign(a,b)==0 for a,b in zip(boxes,boxes[1:])))
        self.assertTrue(max(v[0] for v in boxes)>min(v[1] for v in boxes))
