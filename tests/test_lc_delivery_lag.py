import unittest
from types import SimpleNamespace as Model

from scripts.lc_evidence import delivery_lag as lag


class TestLag(unittest.TestCase):
    def test_fixed_lanes(self):
        seq = sum([lag.pairs(i) for i in range(4)],[])
        self.assertEqual(len(seq),176)
        self.assertEqual(set(seq),{(d,k) for d in lag.DAYS for k in range(8)})
        with self.assertRaises(ValueError):
            lag.pairs(4)

    def test_single_lag_loading(self):
        m = Model(now=.5,later=.5,end=0.,primitive=(.4,.2),p=Model(shock_persistence=(.75,.5)))
        terms = {d:dict(slope=[[1.,0.],[0.,1.]],gap=[4.,-6.]) for d in lag.DAYS}
        result = lag.proposal(Model(m=m),terms)
        for z in result.values():
            self.assertEqual(z['response']['nearest']['control'],[.875*.4,-.1])
        self.assertNotIn('radii',terms[lag.DAYS[0]])
        del terms[lag.DAYS[-1]]
        with self.assertRaises(ValueError):
            lag.proposal(Model(m=m),terms)
