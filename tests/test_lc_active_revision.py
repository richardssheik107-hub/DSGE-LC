import copy
import unittest
from collections import Counter

import numpy as np

from scripts.lc_evidence import active_revision as m
from scripts.lc_evidence.record import read


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = m.lines.validate(read(m.lines.OUT))['cases']
        cls.v = m.validate(read(m.OUT))
        cls.b = cls.v['cases']

    def test_all_designs(self):
        self.assertEqual(len(self.a),96)
        self.assertEqual(len(self.b),576)
        for i,r in enumerate(self.b):
            self.assertEqual(r['id'],i)
            for k,v in self.a[i//6]['case'].items():
                self.assertEqual(r['case'][k],v)
            self.assertTrue(r['supported'])
            self.assertEqual(r['raw']['failed'],16)
            self.assertGreater(r['raw']['peak'],1.e-8)
        self.assertEqual(Counter(x['case']['friction'] for x in self.a if x['now'][0]>0),{1:3,4:12})
        self.assertLess(max(x['now'][1] for x in self.a),0.)

    def test_conditional_groups(self):
        for known in m.PLAN['early']:
            a = m.lines.Lines(next(m.lines.designs()))
            g = m.ed.groups(a,known)
            self.assertEqual(g.shape,(16,16))
            np.testing.assert_allclose(g@g,g)
            obs = a.eps[:,known]
            mask = np.all(obs[:,None,:]==obs[None,:,:],axis=2)
            np.testing.assert_allclose(g,mask/mask.sum(1,keepdims=True))
            for i in set(range(4))-set(known):
                np.testing.assert_allclose(g@a.eps[:,i],0.)

    def test_lagged_components(self):
        both = []
        for r in self.b:
            case = r['case']
            known = set(case['known'])
            self.assertTrue(all(abs(x)<1e-13 for j,x in enumerate(r['update']) if j not in known))
            for h in ('now','lag'):
                self.assertAlmostEqual(r[h]['total']-r[h]['updated'],r[h]['miss'],places=10)
            if all(min(r[h]['total'],r[h]['updated'])>0 for h in ('now','lag')):
                both.append(r)
        self.assertEqual(len(both),87)
        self.assertEqual(sum(r['now']['initial']<0 for r in both),72)
        self.assertLess(max(r['lag']['miss'] for r in self.b),.002)

    def test_unobserved_signal_rejected(self):
        a = copy.deepcopy(self.v)
        a['cases'][0]['update'][2] = .001
        with self.assertRaises(ValueError):
            m.validate(a)
