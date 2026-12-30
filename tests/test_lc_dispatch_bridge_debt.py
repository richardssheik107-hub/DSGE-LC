"""#955. Synthetic constraints and source-free negative checks."""
from copy import deepcopy
from fractions import Fraction as Q
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_bridge_debt as m


def example(cost,radius=Q(0),shadow=None):
    # W = 2, B = 1 and sum(G) = 1 imply q = 1 before tolerance.
    return m.envelope(cost,Q(2),Q(1),[Q(1,16)]*16,[Q(1,16)]*16,
                      [Q(1)]*16 if shadow is None else shadow,radius)


class BridgeDebt(TestCase):
    def test_positive_control(self):
        lo,hi,buf = example(Q(1))
        self.assertLess(lo,1)
        self.assertGreater(hi,1)
        self.assertLess(buf,0)

    def test_conflict_and_relaxation(self):
        cost = Q(99,100)
        lo,hi,buf = example(cost)
        self.assertGreater(lo,hi)
        self.assertEqual(lo-hi,buf)
        self.assertGreater(example(cost,Q(1,1000))[2],0)
        self.assertLess(example(cost,Q(1,20))[2],0)

    def test_both_copies_fixed(self):
        s = Q(1,100)
        a = [Q(1)]*16
        a[6:8] = [Q(2)]*2
        b = list(reversed(a))
        lo,cap,margin = example(Q(1),s,a)
        self.assertEqual((lo,cap),example(Q(1),s,b)[:2])
        self.assertGreater(margin,example(Q(1),s,b)[2])

    def test_refuse_bad_support(self):
        for v in ([Q(1)]*14,[Q(2)]+[Q(1)]*15,[Q(0)]*16):
            with self.assertRaises(ValueError):
                example(Q(1),shadow=v)
        with self.assertRaises(ValueError):
            example(Q(1),Q(1,2))

    def test_dual_signed_parts_and_protection(self):
        parts,room = m.functional(np.array([[0.,2.],[1.,1.]]),np.array([3.,1.]),np.array([1.,2.]))
        self.assertEqual(parts,[1,-6])
        self.assertEqual(room,4*m.EPS)
        with self.assertRaises(ValueError):
            m.functional(np.ones((2,2)),np.ones(2),np.zeros(2))

    def test_receipt(self):
        record = m.read(m.PUBLIC)
        self.assertEqual(m.verify(record),'conditional_only')
        for path,value in [(('solutions',),1),(('replays',),3),(('decision',),'global'),
                           (('cases','mixed','buffer'),[-1.,-1.]),
                           (('cases','local','gap'),[0.,0.]),
                           (('mixed','raw','allowance'),[0.,0.])]:
            obj = deepcopy(record)
            loc = obj
            for key in path[:-1]:
                loc = loc[key]
            loc[path[-1]] = value
            with self.assertRaises(ValueError):
                m.check(obj)
        record['hash'] = '0'*64
        with self.assertRaises(ValueError):
            m.verify(record)
