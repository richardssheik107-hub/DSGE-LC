import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_dated_archive as job
from scripts.lc_evidence.record import digest


class DatedArchiveTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.head = {'id':699,'child':0}
        self.x = [np.full((8**j,2),float(j)) for j in range(5)]
        self.v = [np.full((8**j,2+int(j==1)),float(-j)) for j in range(5)]

    def certify(self, attempt, **changes):
        f = self.folder
        (f/'registration.json').write_text(json.dumps(self.head),encoding='utf8')
        (f/'trial.json').write_text(json.dumps(attempt),encoding='utf8')
        receipt = dict(dict(edition='B',registration=digest(f/'registration.json'),
                            trial=digest(f/'trial.json'),passed=attempt['passed']),**changes)
        (f/'review.json').write_text(json.dumps(receipt),encoding='utf8')

    def accepted(self):
        sha = job.save(self.folder,self.x,self.v)
        return dict(sha=sha,passed=True,checks=dict(failed={},bad={}),
                    trace=[dict(alpha=0.,limit=.01),dict(alpha=.125,limit=1.e-10)],details={'preserved':1})

    def test_exact_roundtrip_and_exclusive_write(self):
        trial = self.accepted()
        self.assertEqual(trial['sha'],digest(self.folder/job.TREE))
        with self.assertRaises(FileExistsError):
            job.save(self.folder,self.x,self.v)
        for saved,initial in zip(job.load(self.folder,trial['sha']),(self.x,self.v),strict=True):
            for a,b in zip(saved,initial,strict=True):
                np.testing.assert_array_equal(a,b)
        self.certify(trial)
        self.assertEqual(job.review(self.folder,self.head),trial)
        with self.assertRaisesRegex(ValueError,'tree digest'):
            job.load(self.folder,'b'*64)

    def test_rejects_wrong_members_shapes_and_nonfinite_data(self):
        for bad in (self.x[:-1], [*self.x[:4],np.ones((10,2))], [*self.x[:4],np.full((4096,2),np.nan)]):
            with self.subTest(layers=len(bad)), self.assertRaises(ValueError):
                job.save(self.folder,bad,self.v)
            self.assertFalse((self.folder/job.TREE).exists())
        path = self.folder/job.TREE
        np.savez(path,x0=self.x[0])
        with self.assertRaisesRegex(ValueError,'Exact tree members'):
            job.load(self.folder,digest(path))

    def test_trial_cannot_pass_on_missing_trace_or_blockers(self):
        trial = self.accepted()
        for updates in (dict(trace=[]),dict(trace=[dict(alpha=0.,limit=2.e-8)]),
                        dict(checks=dict(failed={'ledger':.1})),dict(checks=dict(bad={'floor':0})),
                        dict(checks=None)):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError,'numerical gate'):
                self.certify(dict(trial,**updates))
                job.review(self.folder,self.head)
        for alpha in (.3,True,.00001):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError,'registered dyadic'):
                self.certify(dict(trial,trace=[dict(alpha=0.,limit=.1),dict(alpha=alpha,limit=0.)]))
                job.review(self.folder,self.head)

    def test_empty_trace_numerical_failure_and_exact_b_review(self):
        trial = dict(error='FloatingPointError',trace=[],passed=False,checks=None,detail='original')
        self.certify(trial)
        self.assertEqual(job.review(self.folder,self.head),trial)
        with self.assertRaisesRegex(ValueError,'registered input'):
            job.review(self.folder,dict(self.head,child=False))
        for changes in (dict(edition='A'),dict(passed=0),dict(extra='unregistered'),dict(trial='b'*64)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError,'Exact B receipt'):
                self.certify(trial,**changes)
                job.review(self.folder,self.head)
        self.certify(trial)
        job.save(self.folder,self.x,self.v)
        with self.assertRaisesRegex(ValueError,'Unexpected archive members'):
            job.review(self.folder,self.head)
