import unittest
from scripts.lc_evidence import dispatch_industry_ring_sources as s


class ChangeBoundary(unittest.TestCase):
    def test_third_ring(self):
        a = dict(R=11,C=21,O=31,T=63)
        self.assertEqual(s.boxes(a,'RC','printed'),(31.,33.))
        self.assertEqual(s.boxes(a,'RCO','printed'),(62.5,63.5))
        self.assertEqual(s.boxes(a,'RCO','outer'),(48.,78.))

    def test_retention_can_reverse_direction(self):
        a = dict(R=1000,C=2000,O=500,T=3500)
        b = dict(R=980,C=2010,O=500,T=3490)
        l,u = s.boxes(a,'RC','printed')
        c,d = s.boxes(b,'RC','printed')
        self.assertGreater(l,d)
        self.assertGreater(c,.99*u)
