import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import live_combined_report as a


class Combined(unittest.TestCase):
    def test_missing_sibling_is_not_consistency(self):
        r = a.update(None,None,None,[np.ones(32) for i in range(7)])
        self.assertEqual(r['solved'],7)
        self.assertNotIn('consistent',r)

    def test_paired(self):
        d = a.validate(a.read(a.OUT))
        self.assertEqual(d['cases'][0]['signals'],d['cases'][1]['signals'])
        for c in d['cases']:
            self.assertEqual(c['case'][0],3)
            self.assertEqual(c['case'][2],'worker')
            self.assertEqual(sum(len(s['records']) for s in c['scenarios']),18)

    def test_no_optimistic_summary(self):
        d = deepcopy(a.read(a.OUT))
        d['cases'][0]['scenarios'][0]['complete'] = not d['cases'][0]['scenarios'][0]['complete']
        with self.assertRaises(ValueError):
            a.validate(d)
