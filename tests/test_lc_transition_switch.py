"""Cross-panel accounting and exhaustive stress-tree validation."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import stress_tail_report as r, transition_split as s
from scripts.lc_evidence.record import read


class Split(unittest.TestCase):
    def test_disjoint_panel_pairs(self):
        d = np.random.default_rng(1024).normal(size=(5,4,7,2))*.01
        point,leaves = s.jackknife(*s.products(d))
        total = np.mean([np.cov(x.T) for panel in d for x in panel],axis=0)
        pairs = [np.cov((x-y).T)/2 for a,first in enumerate(d) for b,second in enumerate(d)
                 if a!=b for x in first for y in second]
        for k,index in [('_cov',(0,1)),('_q',(1,1)),('_p',(0,0))]:
            self.assertAlmostEqual(point['total'+k],total[index],14)
            self.assertAlmostEqual(point['scatter'+k],np.mean(pairs,axis=0)[index],14)
        self.assertEqual(len(leaves),5)
        self.assertGreater(s.se(leaves,'scatter_corr'),0.)

    def test_common_transition_reverses_total(self):
        a = np.linspace(-.01,.01,5)
        d = np.repeat(np.array([np.stack([a,-a],1),np.stack([-a,a],1)])[None],5,axis=0)
        q = s.jackknife(*s.products(d+2*a[None,None,:,None]))[0]
        self.assertAlmostEqual(q['total'],.6)
        self.assertAlmostEqual(q['common'],.8)
        self.assertAlmostEqual(q['scatter_corr'],-1.)

    def test_windows_keep_boundary_separate(self):
        a = np.exp(np.random.default_rng(913).normal(size=(3,8,69,2))*.03)
        target = read(s.linear.OUT)['summary']['targets']
        first = s.joint_windows(a,target)
        a[:,:,34:]*=10.
        second = s.joint_windows(a,target)
        self.assertEqual(first['counts'],second['counts'])
        for k in ('early','late','variance_ratio'):
            self.assertAlmostEqual(first[k],second[k],12)

    def test_fail_closed(self):
        for a in (np.zeros((3,4,7,2)),np.full((6,3,7,2),np.nan)):
            with self.assertRaises(ValueError):
                s.jackknife(*s.products(a))

    def test_public_split(self):
        x = s.validate(read(s.OUT))
        self.assertEqual(len(x['rows']),42)
        y = copy.deepcopy(x)
        y['rows'][6]['common'] += .01
        with self.assertRaises(ValueError):
            s.validate(y)
        y = copy.deepcopy(x)
        y['joint'][3]['counts']['all'] = 3073
        with self.assertRaises(ValueError):
            s.validate(y)


class Switch(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[i,h,1,3e-10,1e-15,.01,.02,.03,.04]
                           for h in range(65,69) for i in range(8**(h-64))])

    def test_earliest_only_once(self):
        self.a[[1,16,72+64,4680-1],2:4] = [0,2e-8]
        first,bad,layers = r.first_hit(self.a[::-1])
        self.assertEqual(len(bad),4)
        self.assertEqual((first<99).sum(),513)
        self.assertEqual([x['first'] for x in layers],[512,0,0,1])
        self.assertEqual(first[-1],68)

    def test_no_bad_collapse(self):
        for col,number in [(0,2),(1,67),(2,0),(3,1.2e-8),(4,1.2e-12),(5,-.01),(8,0)]:
            z = self.a.copy()
            z[0,col] = number
            with self.assertRaises(ValueError):
                r.first_hit(z)

    def test_event_and_coverage(self):
        tasks = r.tail.tasks()
        self.assertEqual(len(tasks),448)
        self.assertEqual(len({(z[1],z[2]) for z in tasks}),448)
        for _,i,k,pair,_,seq in tasks[:7]:
            self.assertEqual((k,pair),(1013,85))
            self.assertEqual(seq.tolist(),[[5]*61+[10,13,5,14,1]])

    def test_flip_labels(self):
        codes = np.arange(4096)
        for j in range(12):
            digits = np.array([[int(k) for k in f'{code:012b}'] for code in codes])
            first = np.where(digits[:,j],68,99)
            test = r.paired_signs(first)
            self.assertEqual(test[j]['rise'],2048)
            self.assertEqual(test[j]['fall'],0)
            self.assertEqual(test[j]['h'],65+j//3)
            self.assertEqual(sum(u['changed'] for u in test),2048)

    def test_public_stress(self):
        x = r.validate(read(r.OUT))
        self.assertEqual(sum(z['n'] for z in x['trees']),32760)
        self.assertEqual(sum(z['n'] for z in x['groups']),29568)
        self.assertFalse(x['passed'])
        for key in ('failed','lost','rejected'):
            y = copy.deepcopy(x)
            y[key] -= 1
            with self.assertRaises(ValueError):
                r.validate(y)
