import unittest
from scripts.lc_evidence import dispatch_industry_opening_clock as c


class ClockTests(unittest.TestCase):
    def test_complete(self):
        x = dict(branches=9360,limit=1.e-8,bad=False,failed=[],passed=True,fraction=1.)
        self.assertTrue(c.verify_checks(dict(checks=[x,x],passed=True)))
        self.assertFalse(c.verify_checks(dict(checks=[x],passed=True)))
        self.assertFalse(c.verify_checks(dict(checks=[x,dict(x,limit=1.01e-8)],passed=True)))

    def test_interval(self):
        u = dict(low=[-1.,2.],high=[.3,-3.])
        v = dict(low=[.4,2.],high=[1.,3.],member=False)
        self.assertTrue(c.separation(dict(plan=u,quote=v),0))
        self.assertFalse(c.separation(dict(plan=u,quote=v),1))

    def test_budget(self):
        self.assertFalse(set(c.NEW)&set(c.OLD))
        self.assertEqual(c.PILOT,('2026-01',0))
        self.assertEqual(len(c.NEW)*8,16)
