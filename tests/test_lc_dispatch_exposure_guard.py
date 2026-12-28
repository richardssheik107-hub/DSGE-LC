"""The frozen archive must not count a failed attempt as checked edges."""
import unittest
from pathlib import Path

from scripts.lc_evidence import dispatch_exposure_guard as guard


class ExposureGuard(unittest.TestCase):
    def setUp(self):
        self.p = Path(__file__)
        self.failure = dict(error='ValueError', detail='numerical exception', passed=False)
        self.result = dict(passed=True, checks={'passed': True}, sha=guard.digest(self.p),
                           trace=[], stop='internal')

    def test_solution(self):
        self.assertTrue(guard.classify(self.result, self.p))
        with self.assertRaises(ValueError):
            guard.classify(dict(self.result, sha='0'*64), self.p)

    def test_error(self):
        self.assertFalse(guard.classify(self.failure, self.p.with_suffix('.npz')))
        with self.assertRaises(ValueError):
            guard.classify(self.failure, self.p)

    def test_mixed(self):
        for row in (dict(self.result, error='ValueError'), dict(self.failure, sha=self.result['sha']),
                    dict(self.result, passed=1), dict(self.result, checks={'passed': 1})):
            with self.assertRaises(ValueError):
                guard.classify(row, self.p)
