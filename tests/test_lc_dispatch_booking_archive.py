import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_booking_archive as job
from scripts.lc_evidence.record import digest, read


class BookingArchiveTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def folder(self, j):
        folder = self.root/f'j{j}'
        folder.mkdir()
        return folder

    @staticmethod
    def arrays(j):
        X = [np.full((8**i,27+int(i==j)),float(i)) for i in range(5)]
        V = [np.full((8**i,32+int(i==j-1)),float(-i)) for i in range(5)]
        X[j][:,27] = 2.
        V[j-1][:,32] = .5
        return X,V

    @staticmethod
    def attempt(folder, j, trial):
        head = dict(id=703,sha256_lf={'code':'fingerprint'},original={'source':'sealed'},layer=j)
        (folder/'registration.json').write_text(json.dumps(head),encoding='utf8')
        (folder/'trial.json').write_text(json.dumps(trial),encoding='utf8')
        return head

    def test_both_target_layers_write_once_and_preserve_primals(self):
        for j in (1,2):
            with self.subTest(j=j):
                folder = self.folder(j)
                X,V = self.arrays(j)
                sha = job.save(folder,X,V,j)
                self.assertEqual(sha,digest(folder/job.TREE))
                with self.assertRaises(FileExistsError):
                    job.save(folder,X,V,j)
                with self.assertRaisesRegex(ValueError,'added coordinates'):
                    job.load(folder,sha,3-j)
                for a,b in zip((*X,*V),sum(job.load(folder,sha,j),[]),strict=True):
                    np.testing.assert_array_equal(a,b)
                trial = dict(sha=sha,trace=[dict(alpha=0.,limit=.1),dict(alpha=.125,limit=1.e-10)],
                             checks=dict(failed={},bad={}),passed=True)
                head = self.attempt(folder,j,trial)
                self.assertEqual(job.sign(folder,head,j),trial)
                self.assertEqual(job.review(folder,head,j),trial)
                self.assertEqual(read(folder/'review.json'),dict(edition='B',passed=True,
                    registration=digest(folder/'registration.json'),trial=digest(folder/'trial.json')))
                with self.assertRaisesRegex(ValueError,'registered booking'):
                    job.review(folder,head,3-j)

    def test_rejects_other_modified_layers_and_nonfinite_booking(self):
        folder = self.folder(1)
        X,V = self.arrays(1)
        bad = [*X[:3],np.zeros((512,28)),X[4]]
        with self.assertRaisesRegex(ValueError,'added coordinates'):
            job.save(folder,bad,V,1)
        V[0][0,32] = np.nan
        with self.assertRaisesRegex(ValueError,'Real finite arrays'):
            job.save(folder,X,V,1)
        self.assertFalse((folder/job.TREE).exists())
        with self.assertRaisesRegex(ValueError,'target layer'):
            job.save(folder,X,V,True)

    def test_failed_attempt_and_bad_existing_receipt_are_never_replaced(self):
        folder = self.folder(1)
        failure = dict(error='ArithmeticError',trace=[],checks=None,passed=False,detail='original')
        head = self.attempt(folder,1,failure)
        self.assertEqual(job.sign(folder,head,1),failure)
        with patch.object(job,'_publish') as publish:
            self.assertEqual(job.sign(folder,head,1),failure)
        publish.assert_not_called()
        path = folder/'review.json'
        wrong = dict(read(path),passed=0)
        path.write_text(json.dumps(wrong),encoding='utf8')
        untouched = path.read_bytes()
        with self.assertRaisesRegex(ValueError,'independent booking receipt'):
            job.sign(folder,head,1)
        self.assertEqual(path.read_bytes(),untouched)

    def test_bad_trace_or_blocker_never_creates_a_receipt(self):
        folder = self.folder(2)
        sha = job.save(folder,*self.arrays(2),2)
        valid = dict(sha=sha,trace=[dict(alpha=0.,limit=1.e-10)],checks={},passed=True)
        for bad in (dict(trace=[dict(alpha=.5,limit=1.e-10)]),dict(trace=[dict(alpha=0.,limit=1.e-7)]),
                    dict(checks={'bad':{'stock':0.}}),dict(passed=1),dict(sha='0'*64)):
            with self.subTest(bad=bad):
                head = self.attempt(folder,2,dict(valid,**bad))
                with self.assertRaises(ValueError):
                    job.sign(folder,head,2)
                self.assertFalse((folder/'review.json').exists())
