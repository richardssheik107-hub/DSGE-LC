import unittest

from scripts.lc_evidence import dispatch_industry_split as s


class PhysicalDecision(unittest.TestCase):
    def test_witness_and_residual(self):
        import numpy as np
        _,r = s.gates.solve(np.full((6,2),.5),np.ones((6,2)),(.97,.45,.8))
        self.assertTrue(s.check(r,6))
        self.assertTrue(r['exclusive'])
        r['primal'] = 1.e-6
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            s.check(r,6)

    def test_budget_is_not_a_failure_certificate(self):
        import numpy as np
        _,r = s.gates.solve(np.full((6,2),.5),np.ones((6,2)),(.97,.45,.8))
        r.update(ok=False,status='unresolved',exclusive=None)
        self.assertFalse(s.check(r,6))
