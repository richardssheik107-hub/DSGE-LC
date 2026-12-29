import unittest
from math import log
import numpy as np
from scripts.lc_evidence import dispatch_industry_roll_news as m


def quote(d):
    return dict(legs=[dict(code=d+i,missing=False,active=True,in_range=True,close=10+i+d,settle=10+i+d)
                      for i in range(3)])


class CodePreserving(unittest.TestCase):
    def test_no_revaluation(self):
        a = m.quoted(quote(1),quote(2),'close')
        self.assertEqual(a['news'],0.)
        self.assertAlmostEqual(a['roll'],log(12/11))

    def test_no_substitution(self):
        with self.assertRaises(Exception):
            m.quoted(quote(2),quote(4),'close')
        a = quote(2)
        a['legs'][1]['in_range'] = False
        self.assertNotIn('carry',m.quoted(a,quote(3),'settle'))

    def test_opposite_legs(self):
        paths = dict(roll=np.array([.1,.1]),news=np.array([.1,0.]),carry=np.array([0.,.1]),
                     hull_min=-.1,hull_max=.1)
        v = m.compare(dict(carry=.0,news=.0,roll=.0),paths,0.)
        self.assertEqual(v['distance']['news'],0.)
        self.assertEqual(v['distance']['carry'],0.)
        self.assertEqual(v['distance']['joint'],.1)
