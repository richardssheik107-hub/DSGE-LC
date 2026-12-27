"""The public receipt exposes marginal counts only."""
from copy import deepcopy
import unittest
from scripts.lc_evidence import dispatch_gap_release as release


class ReleaseTests(unittest.TestCase):
    def test_committed_receipt(self):
        release.verify(release.read(release.PUBLIC))

    def test_prevent_expanding_schema(self):
        x = deepcopy(release.read(release.PUBLIC))
        x['results']['outer1']['records'] = []
        with self.assertRaises(ValueError):
            release.verify(x)

    def test_counts_are_natural_numbers(self):
        for bad in ([-1,1,0],[True,0,0],[1,1,0]):
            with self.assertRaises(ValueError):
                release.counts(dict(zip(release.STATES,bad)),release.STATES,1)
