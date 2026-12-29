"""Feasibility reports cannot upgrade unresolved intervals or ignore a prior impossibility."""
from unittest import TestCase
from scripts.lc_evidence import dispatch_industry_paths as check


class CohortGates(TestCase):
    def setUp(self):
        self.cell = dict(ok=True,lower=.1,upper=.10000001,gap=1.e-8,floor=.05,
                         primal=0.,dual=0.,recursion=0.,zero_feasible=False,separation=.01)

    def test_lower(self):
        self.assertTrue(check.valid(self.cell))
        self.assertFalse(check.valid(dict(ok=False)))
        with self.assertRaises(ValueError):
            check.valid(dict(self.cell,floor=.2))

    def test_no_zero(self):
        with self.assertRaises(ValueError):
            check.valid(dict(self.cell,separation=0.))
        with self.assertRaises(ValueError):
            check.valid(dict(self.cell,zero_feasible=True))
