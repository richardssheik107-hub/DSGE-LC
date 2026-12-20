"""Portable case-26 precision checks. Full archived replay is a separate local command."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import reserved_precision as rp
from scripts.lc_evidence.record import read


class TestReservedPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = rp.validate(read(rp.OUT))

    def test_same_visits(self):
        r = self.rec
        self.assertEqual((r['states'],r['distinct'],r['overlap']),(107,102,3))
        self.assertEqual([d['n'] for d in r['by_path'].values()],[22,33,4])
        self.assertEqual([t['failed'] for t in r['controls'].values()],[48,48,46,25,12,9,0])
        self.assertEqual([t['failed'] for t in r['failed'].values()],[59,59,59,59,59,58,59])
        self.assertEqual(r['R7_smaller_than_T7'],[56,3])
        self.assertFalse(r['original_joint_pass'])
        self.assertLess(r['replay'],1e-12)

    def test_dominance_is_not_exclusivity(self):
        t = self.rec['failed']['R7']
        self.assertEqual(t['binding'],{rp.PRODUCER:59})
        self.assertEqual((t['exceed']['stock_interior'],t['other_failed']),(45,45))
        self.assertEqual(t['where'],[11,68])
        self.assertGreater(t['min_free'],0)
        for group in ('failed','controls','diagnostics'):
            for row in self.rec[group].values():
                self.assertGreater(row['floor'],0)
                self.assertLess(row['settlement'],rp.PLAN['settlement'])
                self.assertLess(row['crosscheck'],1e-14)

    def test_conserving_diagnostics(self):
        base = np.linspace(-.25,.25,20)
        x = np.array([base-.05,base+.13])
        frozen = x.copy()
        for kind in rp.DIAGNOSTICS:
            v = rp.redistribute(x,base,kind)
            np.testing.assert_array_equal(v[:,:11],x[:,:11])
            np.testing.assert_array_equal(v[:,14:],x[:,14:])
            np.testing.assert_array_equal(x,frozen)
            if kind=='all':
                np.testing.assert_allclose(v[:,11:14],np.tile(base[11:14],(2,1)))
            else:
                np.testing.assert_allclose(v[:,11:14].sum(1),x[:,11:14].sum(1),atol=1e-14)
                j = 13 if kind=='D_W' else 12
                np.testing.assert_array_equal(v[:,25-j],x[:,25-j])
                target = (base[j]+x[:,j])/2 if kind=='half_I_W' else np.full(len(x),base[j])
                np.testing.assert_allclose(v[:,j],target)
        self.assertEqual([d['failed'] for d in self.rec['diagnostics'].values()],[0,0,56,0])
        self.assertEqual(self.rec['diagnostics']['half_I_W']['smaller'],59)
        with self.assertRaises(ValueError):
            rp.redistribute(x,base,'unknown')

    def test_decimal_euler_all_branches(self):
        m = SimpleNamespace(prob=np.full(16,1/16),p=SimpleNamespace(beta=.99,gamma=(1,2,2,2)))
        a = dict(consumption=np.ones((2,4)),bond_price=np.array([.99,.98]))
        f = dict(consumption=np.ones((32,4)))
        f['consumption'][0,1] = 2.
        f['consumption'][-1,0] = .5
        actual = rp.bond_errors(m,a,f)
        expect = np.array([[0.,.99*.75/16,0.,0.],[-.01-.99/16,-.01,-.01,-.01]])
        np.testing.assert_allclose(actual,expect,atol=1e-15,rtol=0)
        f['consumption'][1,2] = 0
        with self.assertRaises(ValueError):
            rp.bond_errors(m,a,f)

    def test_cannot_replace_the_original_result(self):
        for field,value in [('original_joint_pass',True),('weights',{}),('states',106),
                            ('failed',self.rec['diagnostics']),('replay',1e-6)]:
            r = deepcopy(self.rec)
            r[field] = value
            with self.assertRaises(ValueError):
                rp.validate(r)
