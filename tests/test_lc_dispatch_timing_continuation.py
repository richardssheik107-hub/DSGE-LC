"""Preserve a failed or incomplete handoff."""
import unittest

from scripts.lc_evidence import dispatch_timing_continuation as m


class Connection(unittest.TestCase):
    def setUp(self):
        self.r = [dict(child=k,passed=True,limit=1.e-10,
                       checks=[dict(passed=True,peak=1.e-10) for _ in range(2)]) for k in m.ORDER]
        self.p = [dict(passed=True,sign=k,raw=dict(limit=8.e-9),scaled=dict(limit=9.e-9))
                  for k in m.old.SIGNS]

    def test_registration(self):
        self.assertEqual(len(m.signature()),64)

    def test_partial(self):
        for j in range(8):
            self.assertFalse(m.verdict(self.r[:j]))
            self.assertEqual(m.decision(self.r[:j],[]),'unverified')
            with self.assertRaises(ValueError):
                m.decision(self.r[:j],self.p)

    def test_repeat(self):
        self.assertFalse(m.verdict(self.r[:7]+self.r[:1]))

    def test_margin(self):
        self.r[1]['checks'][1]['passed'] = False
        self.assertFalse(m.verdict(self.r))

    def test_scaled(self):
        self.assertEqual(m.decision(self.r,self.p),'local_pass')
        self.p[1]['scaled']['limit'] = 1.01e-8
        self.assertEqual(m.decision(self.r,self.p),'parent_failure')

    def test_raw(self):
        self.p[0]['raw']['limit'] = 1.01e-8
        self.assertEqual(m.decision(self.r,self.p),'parent_failure')

    def test_domain(self):
        self.p[0]['passed'] = False
        self.assertEqual(m.decision(self.r,self.p),'parent_failure')
