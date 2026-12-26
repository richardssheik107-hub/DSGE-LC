import unittest
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.
from scripts.lc_evidence import delivery_lag_crosscheck as check


class CalendarLP(unittest.TestCase):
    def test_shared_boundary(self):
        data = [(-.6,1.,1.,.1)]*3
        for kind in ('direction','level'):
            self.assertEqual(check.panel(data,(3,),kind),
                             dict(independent=3,segments=0,longest=1,max_months=2,all=0))
            self.assertEqual(check.panel(data,(1,1,1),kind)['all'],1)

    def test_flat_and_strict_have_different_endpoints(self):
        a = check.BAND
        self.assertTrue(check.feasible([(a,0.,0.,0.)],'direction'))
        self.assertFalse(check.feasible([(a,0.,0.,1.)],'direction'))
        self.assertFalse(check.feasible([(-a,0.,0.,-1.)],'direction'))
        self.assertTrue(check.feasible([(0.,0.,0.,a)],'level'))

    def test_comparison_requires_existing_archive(self):
        with self.assertRaises(ValueError):
            check.verify(check.ROOT)
