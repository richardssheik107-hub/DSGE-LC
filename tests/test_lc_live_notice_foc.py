import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_notice_foc as s


class ScheduleTest(unittest.TestCase):
    def test_two_prices_of_time(self):
        q = np.repeat([1.,3.],8)
        w = np.repeat([3.,1.],8)
        a = s.distance(1.5,q,w,2.,1.e-8)
        self.assertEqual(a['plain'],-.25)
        self.assertEqual(a['discount'],.25)
        self.assertEqual(a['raw'],0.)
        self.assertEqual(a['gap'],0.)
        b = s.distance(2.,q,w,2.,1.e-8)
        self.assertEqual(b['raw'],1.)
        self.assertEqual(b['minraw'],0.)
        c = s.distance(.5,q,w,2.,1.e-8)
        self.assertEqual(c['minraw'],1.5)
        self.assertEqual(c['below'],1)
        self.assertEqual(c['outside'],.25)

    def test_unfinished(self):
        self.assertEqual(s.panel([None,{},None],[1,1,0]),dict(dates=2,failed=1))

    def test_witness(self):
        r = deepcopy(s.validate(s.read(s.OUT)))
        r['cases'][0]['setup']['original']['passed'] = 0
        with self.assertRaises(ValueError):
            s.validate(r)
