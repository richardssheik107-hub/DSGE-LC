"""Regression gates for the archived handoff, cold audit and revised C policy."""
import unittest

import numpy as np

from scripts.lc_evidence import stress_joint_report as result
from scripts.lc_evidence.record import read


class TestExtended(unittest.TestCase):
    def test_same_stress_new_draws(self):
        original = list(result.old.suite.streams())
        joint = list(result.joint.streams())
        self.assertEqual(len(original),208)
        self.assertEqual(len(joint),112)
        for j in range(16):
            self.assertEqual(original[j][:-1],joint[j][:-1])
            np.testing.assert_array_equal(original[j][-1],joint[j][-1])
        x,y = [{z[-1].tobytes() for z in tab if z[0]=='iid'} for tab in (original,joint)]
        self.assertEqual((len(x),len(y)),(128,64))
        self.assertFalse(x&y)
        for suite,n in [(result.old.suite,103488),(result.joint,59136)]:
            jobs = list(suite.tasks())
            self.assertEqual(sum(v[-1].size for v in jobs),n)
            for k in range(0,len(jobs),7):
                self.assertEqual([v[1] for v in jobs[k:k+7]],list(range(7)))
                for v in jobs[k:k+7]:
                    np.testing.assert_array_equal(v[-1],jobs[k][-1])

    def test_first_handoff(self):
        r = result.old.validate(read(result.old.OUT))
        self.assertFalse(r['passed'])
        self.assertEqual(sum(x['layers'][2]['failed'] for x in r['bridges']),1784)
        self.assertTrue(all(x['layers'][k]['failed']==0 for x in r['bridges'] for k in (0,1,3)))
        self.assertTrue(all(x['layers'][2]['peak']>1e-8 for x in r['bridges']))

    def test_frozen_replay(self):
        v = result.validate(read(result.OUT))
        b = result.old.validate(read(result.old.OUT))
        self.assertEqual(b['weights'],v['weights'])
        self.assertNotEqual(v['original'],v['weights'])
        self.assertEqual(sum(sum(z['n'] for z in a['layers']) for a in v['bridges']),30583)
        self.assertEqual(len(v['groups']),21)
        self.assertEqual(v['bad'],sum(row['failed'] for row in v['groups']))
        for entry in v['change']:
            self.assertGreater(entry['initial'],entry['scaled'])
            self.assertLessEqual(entry['scaled'],1e-10)
            self.assertGreater(entry['steps'],0)

    def test_paths_and_bridges_both_required(self):
        v = result.validate(read(result.OUT))
        v['passed'] = not v['passed']
        with self.assertRaises(ValueError):
            result.validate(v)


if __name__=='__main__':
    unittest.main()
