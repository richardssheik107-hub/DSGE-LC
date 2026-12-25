import unittest
from copy import deepcopy
import numpy as np
from scripts.lc_evidence import live_deep_report as audit


class Depth(unittest.TestCase):
    def test_paired_zero_changes(self):
        y = {k:np.ones(5) for k in ['q','spot','forward','physical','c','j','hurry']}
        y.update(inv=np.array([0.,1.,0.,0.,1.]),mult=np.zeros((5,6)))
        z = dict(y,inv=np.array([1.,1.,0.,0.,0.]))
        z['mult'] = np.eye(5,6)
        r = audit.spread(y,z)
        self.assertEqual((r['lost'],r['added'],r['both']),(1,1,2))
        self.assertEqual(r['tight'],[0,5])
        self.assertAlmostEqual(r['values']['inv'][2],.4)

    def test_archives(self):
        obj = audit.validate(audit.read(audit.OUT))
        for r in obj['runs']:
            self.assertEqual(r['independent']['branches'],599184)
            self.assertEqual(len(r['delta']),6)
            self.assertTrue(r['delta'][5]['old_projection'])
            self.assertEqual(r['independent']['artifact'],r['witness'])
        q = obj['runs'][0]
        self.assertFalse(q['passed'])
        self.assertTrue(q['independent']['numerical'])
        self.assertEqual(q['bad'],[0]*6+[128])
        leaf = q['independent']['layers'][6]
        self.assertEqual((leaf['fee_only'],leaf['bad_except_fee'],leaf['gross_fee_nonpositive']),(128,0,64))
        self.assertEqual((q['delta'][4]['both'],q['delta'][4]['lost'],q['delta'][4]['added']),(19,13,16))

    def test_numerical_cannot_override_economics(self):
        r = deepcopy(audit.read(audit.OUT))
        r['runs'][0]['passed'] = True
        with self.assertRaises(ValueError):
            audit.validate(r)
