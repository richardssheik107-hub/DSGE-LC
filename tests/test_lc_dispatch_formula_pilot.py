import copy
import unittest

from scripts.lc_evidence import dispatch_formula_pilot as p


class TestPhysicalPilot(unittest.TestCase):
    def test_receipt(self):
        p.verify(p.read(p.PUBLIC))

    def test_failed_gate(self):
        x = copy.deepcopy(p.read(p.PUBLIC))
        self.assertFalse(x['audited'])
        x['audited'] = True
        with self.assertRaises(ValueError):
            p.verify(x)

    def test_covered_not_feasible(self):
        for q in p.read(p.PUBLIC)['status'].values():
            self.assertEqual(q['achieved'],1.)
            self.assertFalse(q['numerical'])
            self.assertFalse(q['financial'])
