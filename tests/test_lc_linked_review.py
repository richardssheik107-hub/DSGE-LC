"""Composition, timing and no-leakage checks on shared-sign experiments."""
from copy import deepcopy
import unittest

import numpy as np
from scripts.lc_evidence import linked_timing as t


class LinkedTests(unittest.TestCase):
    def test_lagged_does_not_use_new_sign(self):
        z = np.zeros((4,27,64,3))
        i = np.arange(27)
        z[0,i,37+i,1] = 1.
        z[1,i,36+i,1] = 1.
        z[2] = z[0]-z[1]
        v = t.parts(z,1)
        self.assertGreater(v['now']['total'],0)
        self.assertLess(v['lag']['total'],0)
        self.assertEqual(v['lag']['age0'],0.)
        self.assertNotEqual(v['lag']['demean'],0.)

    def test_wrong_delay(self):
        z = np.zeros((4,4,4))
        z[0] = np.eye(4)
        z[0,1,1] = z[3,1,0] = 2.**(-.5)
        t.lr.verify_flow(dict(source=0,wait=3),z)
        for i,j in ((1,3),(0,1)):
            with self.assertRaises(ValueError):
                t.lr.verify_flow(dict(source=i,wait=j),z)

    def test_pairs_keep_ids(self):
        sample = {k:float(i) for i,k in enumerate(t.lr.PLAN['keys'])}
        a = t.lr.compare({2:sample,7:sample},{5:sample,7:sample})
        self.assertEqual(a['n'],1)
        self.assertEqual(a['diff']['auto']['up'],0)

    def test_archive(self):
        v = t.lr.validate(t.read(t.lr.OUT))
        self.assertEqual(len(v['cases']),7)
        for s in v['cases'].values():
            self.assertEqual(s['result']['n'],144)
            self.assertEqual(s['exceed'],2304)
            self.assertEqual(s['result']['corr'],0)
            self.assertLess(s['result']['span']['Dmax'][2],v['floor'])
        a = v['cases']['0_1']['result']['span']
        self.assertGreater(a['now_Q'][0],0.)
        self.assertLess(a['lag_Q'][-1],0.)

    def test_signal_identity(self):
        v = t.validate(t.read(t.OUT))
        self.assertEqual(v['zero']['first_only']['different'],48)
        for k in ['fixed','all_real']:
            self.assertLess(v['zero'][k]['peak'],1.e-9)
        a = v['groups']['0_1']
        self.assertGreater(a['q1']['low'],0.)
        self.assertLess(a['q1_change']['high'],0.)
        self.assertLess(a['lag_prior']['high'],0.)
        z = deepcopy(v)
        z['groups']['1_1']['now_revision']['mean'] += .01
        with self.assertRaises(ValueError):
            t.validate(z)
