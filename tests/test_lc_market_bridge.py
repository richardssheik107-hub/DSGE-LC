"""Replay independent local-policy summaries and their calendar controls in one process."""
import unittest
import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import month_sensitivity_geometry as ms, plant_queue_read as pr
from scripts.lc_evidence import summer_timing as su, winter_output as wi


class Calendar(unittest.TestCase):
    def test_existing_scheduler(self):
        ref = linprog([1.,1.],A_eq=[[1.,1.]],b_eq=[1.],method="highs-ds")
        self.assertTrue(ref.success)
        native = ms.solve([1.,1.],A_eq=[[1.,1.]],b_eq=[1.])
        self.assertTrue(native.success)
        self.assertAlmostEqual(ref.fun,native.fun)

    def test_joint(self):
        v = pr.validate(pr.read(pr.OUT))
        self.assertEqual(len(v['solved']),2)
        for name,t in v['solved'].items():
            self.assertNotEqual(t['joint']['policy'],t['stages']['policy'])
            for item in t.values():
                self.assertTrue(item['accepted'])
                self.assertEqual(sum(a['passed'] for a in item['batches'].values()),2776)
            linear = v['linear'][name]
            for period,j in v['interaction'][name].items():
                for k in j:
                    z = [linear[g]['windows'][period]['cor'][k] for g in pr.FAMILIES]
                    self.assertAlmostEqual(np.dot(z,[1.,-1.,-1.,1.]),j[k])
        v['solved'][name]['joint']['batches']['matched']['passed'] -= 1
        with self.assertRaises(ValueError):
            pr.validate(v)

    def test_parent_hash(self):
        for source in (su,wi):
            v=source.read(source.OUT)
            self.assertIn('docs/validation/lc_evidence_month_sensitivity_20261223.json',v['sha256_lf'])
            self.assertIn('scripts/lc_evidence/month_sensitivity_geometry.py',v['sha256_lf'])


if __name__=='__main__':
    unittest.main()
