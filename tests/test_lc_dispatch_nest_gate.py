from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_nest_gate as g


class NestedDecision(TestCase):
    def test_same_address(self):
        x = np.zeros((8,23))
        y = np.full(6,.1)
        x[:4,:4] = y[:4]
        x[4:,8:10] = y[4:]
        a = g.compare(x,y)
        self.assertEqual(a['joint'],4)
        self.assertEqual(a['joint_mark'],0)
        x[0,8:10] = .1
        self.assertEqual(g.compare(x,y)['joint_mark'],1)

    def test_sign_does_not_follow_from_band(self):
        x = np.full((8,23),.003)
        y = x[0,:6].copy()
        y[2] = -.003
        a = g.compare(x,y)
        self.assertEqual((a['joint'],a['joint_mark']),(0,0))
        self.assertLess(a['support'],0.)

    def test_no_offset_across_dates(self):
        def example(x):
            return {k:dict(energy=x,common=x,absolute=[x]*4,joint_mark=1) for k in g.marks.MARKS}
        a,b = g.p.ref.NEW
        items = {k:dict(available=True,old=example(.3),new=example(.2)) for k in (a,b)}
        self.assertTrue(g.admit(items)['expand'])
        key = next(iter(g.marks.MARKS))
        items[b]['new'][key]['absolute'][2] = .31
        self.assertFalse(g.admit(items)['expand'])
        items[b]['available'] = False
        self.assertFalse(g.admit(items)['complete'])

    def test_signatures(self):
        g.verify(g.read(g.PUBLIC))
