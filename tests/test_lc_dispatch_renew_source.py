import json
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_renew_source as job
from scripts.lc_evidence.record import ROOT


class RenewSourceTests(TestCase):
    def setUp(self):
        self.base,self.root = [ROOT.parent/name for name in ('synthetic_base','synthetic_renew')]
        self.original = self.root/'runs636/pair4'
        self.warm = self.root/'runs654/pair4'
        self.diagnosis = self.root/'violation637_4.json'
        self.pin = {'code.py':'a'*64}
        self.sha = dict(old_review='b'*64,old_tree='c'*64,diagnosis='d'*64,
                        warm_header='e'*64,warm_review='f'*64,warm_tree='1'*64)
        self.head = dict(id=636,pair=4,arm='both',sha256_lf=self.pin)
        row = dict(rows=[1,2],worst=2,minimum=-.01)
        issues = [dict(sign=s,minimum=-.01,issues=dict(debt_W={'6':deepcopy(row)})) for s in (9,8)]
        diagnosis = dict(id=637,receipt=self.sha['old_review'],sha256_lf=self.pin,
                         results=issues,summary=job.terminal.alt.check.summarize(issues))
        self.init = dict(converged=True,stop='internal',nodes=8**6,limit=1.e-12,control_sha='9'*64)
        self.warm_head = dict(id=654,pair=4,sha256_lf=self.pin,prior=self.sha['old_review'],
                              parent_sha=self.sha['old_tree'],source=self.sha['diagnosis'],offending=2,
                              derivative=0.,first=dict(limit=.04),initialization=self.init)
        self.files = {
            self.original/'registration.json':(self.head,'1'*64),
            self.original/'review.json':({},self.sha['old_review']),
            self.warm/'registration.json':(self.warm_head,self.sha['warm_header']),
            self.warm/'review.json':({},self.sha['warm_review']),
            self.warm/'trial.json':(dict(sha=self.sha['warm_tree'],trace=[dict(alpha=0.,limit=.04)]),'2'*64),
            self.diagnosis:(diagnosis,self.sha['diagnosis']),
        }
        self.old_audit = dict(passed=False,checks=[dict(sign=s,passed=False,failed={},
                              minima=dict(strict=-.01),bad=dict(strict=-.01)) for s in (9,8)])
        self.new_audit = dict(passed=True,checks=[dict(sign=s,passed=True) for s in (9,8)])
        self.key = dict(day='2000-02',month='2000-01',layer=1,sign=9,cover=.2,ratio=1.,delta=[0.,.1])
        self.x = [np.zeros((1,27)),np.arange(216,dtype=float).reshape(8,27)]+[np.zeros((8,27)) for _ in range(5)]
        self.v = [np.zeros((1,32))]+[np.full((8,32),j,dtype=float) for j in range(1,7)]
        self.t = SimpleNamespace(s=self.x[0][0].copy(),m=SimpleNamespace(),ix=1,mode='near',
                                 closure='worker',ns=27,nu=32,lam=1.)
        self.t.allocation = lambda x,v: v
        self.moved = self.x[1][None].copy()
        self.t.move = lambda x,z: self.moved

    def prepare(self, edition='A'):
        @contextmanager
        def installed(t,arm):
            self.assertIs(t,self.t)
            self.assertEqual(arm,'both')
            t.m.pickup_r = .09375
            try:
                yield t
            finally:
                del t.m.pickup_r

        def record(folder,header,pair):
            self.assertEqual(pair,4)
            if folder==self.original:
                self.assertEqual(header,self.head)
                return self.old_audit,self.sha['old_tree']
            self.assertEqual(folder,self.warm)
            self.assertEqual(header,self.warm_head)
            return self.new_audit,self.sha['warm_tree']

        with ExitStack() as stack:
            stack.enter_context(patch.object(job.archive,'_root',side_effect=lambda p:p))
            stack.enter_context(patch.object(job.archive,'_members'))
            stack.enter_context(patch.object(job.archive,'_receipt',side_effect=self.files.__getitem__))
            stack.enter_context(patch.object(job,'fingerprints',return_value=self.pin))
            stack.enter_context(patch.object(job.terminal,'record',side_effect=record))
            high = stack.enter_context(patch.object(job.high,'prepare',return_value=(self.t,self.key,None,self.head)))
            load = stack.enter_context(patch.object(job.six,'load',return_value=(self.x,self.v)))
            heavy = stack.enter_context(patch.object(job.warm,'prepare',side_effect=AssertionError('No warm re-solve')))
            stack.enter_context(patch.object(job.six.d5.model,'installed',side_effect=installed))
            stack.enter_context(patch.object(job.roll,'seed',side_effect=self.seed))
            result = job.prepare(self.base,self.root,edition)
        high.assert_called_once_with(self.base,self.root,4,edition)
        load.assert_called_once_with(self.warm/'tree.npz',self.sha['warm_tree'])
        heavy.assert_not_called()
        return result

    @staticmethod
    def seed(v,k):
        return [a[k:k+1].copy() for a in v[1:]]

    def test_both_editions_produce_same_bound_opening_and_child_seeds(self):
        t,x,v,a = self.prepare('A')
        self.assertEqual(a,self.prepare('B')[3])
        self.assertIs(t,self.t)
        self.assertFalse(hasattr(t.m,'pickup_r'))
        self.assertIs(x,self.x)
        self.assertIs(v,self.v)
        self.assertEqual(a['key'],self.key)
        self.assertEqual(a['source']['original_tree'],self.sha['old_tree'])
        self.assertEqual(a['source']['warm_tree'],self.sha['warm_tree'])
        self.assertEqual([c['child'] for c in a['children']],list(range(8)))
        self.assertEqual(len({c['opening_sha'] for c in a['children']}),8)
        self.assertEqual(json.loads(json.dumps(a,allow_nan=False)),a)
        with patch.object(job.roll,'seed',side_effect=self.seed):
            opening,seed,proof = job.child(x,v,3)
            self.assertEqual(proof,a['children'][3])
            opening[0],seed[0][0,0] = -1.,-1.
            self.assertGreater(x[1][3,0],0.)
            self.assertEqual(v[1][3,0],1.)
            altered = [u.copy() for u in v]
            altered[1][3,0] += .1
            self.assertNotEqual(job.child(x,altered,3)[2]['seed_sha'],proof['seed_sha'])

    def test_wrong_source_and_signed_warm_failure_block_load(self):
        for field,value in (('parent_sha','0'*64),('prior','0'*64),('source','0'*64),('offending',3)):
            with self.subTest(field=field), patch.dict(self.warm_head,{field:value}):
                with self.assertRaisesRegex(ValueError,'Same signed #654'):
                    self.prepare()
        self.new_audit['passed'] = False
        with self.assertRaisesRegex(ValueError,'must have passed both signs'):
            self.prepare('B')

    def test_rejects_changed_trace_diagnosis_and_child_order(self):
        trial = self.files[self.warm/'trial.json'][0]
        with patch.dict(trial,trace=[dict(alpha=0.,limit=.02)]):
            with self.assertRaisesRegex(ValueError,'registered start'):
                self.prepare()
        diagnosis = self.files[self.diagnosis][0]
        switched = deepcopy(diagnosis['results'])
        switched[1]['issues']['debt_W']['6'].update(rows=[2,3])
        with patch.dict(diagnosis,results=switched):
            with self.assertRaisesRegex(ValueError,'Same worker failures'):
                self.prepare()
        self.moved[:,[0,1]] = self.moved[:,[1,0]]
        with self.assertRaisesRegex(ValueError,'Same eight ordered successors'):
            self.prepare()
