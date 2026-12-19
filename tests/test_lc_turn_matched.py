"""Time indices, signs and levels for the comparison of numerical rules B and D."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import turn_matched_report as study
from scripts.lc_evidence.record import read


class Matched(unittest.TestCase):
    def test_streams(self):
        jobs = list(study.suite.tasks())
        self.assertEqual(len(jobs),1792)
        self.assertEqual(len({(a,p) for mode,a,k,p,seed,t in jobs}),1792)
        panel = np.random.default_rng(202612201001).integers(16,size=(256,66))
        for mode,a,k,p,seed,t in jobs:
            self.assertEqual((mode,seed,k),('paired',202612201001,p))
            np.testing.assert_array_equal(t[0],panel[p])

    def test_complete_levels(self):
        x = np.random.default_rng(6).normal(size=(256,69))
        t = {k:np.exp(x) for k in study.KEYS}
        t['I'] = np.zeros_like(x)
        other = deepcopy(t)
        other['Q'] = np.exp(-x)
        other['I'][1,0] = .01
        result = study.compare(t,other,2)
        self.assertEqual(result['inventory'],1)
        for row in result['windows']:
            self.assertAlmostEqual(row['peak'],2.)
            self.assertEqual(row['changes'],256)
        other['Q'][2,26] = np.nan
        with self.assertRaises(ValueError):
            study.compare(t,other,2)

    def test_receipt(self):
        rec = study.validate(read(study.OUT))
        self.assertEqual(rec['n'],7*256*66)
        for k in ('n','seed','failed'):
            wrong = deepcopy(rec)
            wrong[k] += 1
            with self.assertRaises(ValueError):
                study.validate(wrong)
        rec['groups'][0]['failed'] += 1
        with self.assertRaises(ValueError):
            study.validate(rec)
