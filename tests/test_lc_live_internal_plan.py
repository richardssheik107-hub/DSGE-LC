import unittest
from copy import deepcopy
import numpy as np

from scripts.lc_evidence import live_internal_plan as u


class Internal(unittest.TestCase):
    def test_record(self):
        r = u.validate(u.read(u.OUT))
        self.assertEqual(sum(c['statistics']['n'] for c in r['layers'].values()),10240)
        v = deepcopy(r)
        v['layers'][next(iter(v['layers']))]['raw'] = 1.
        with self.assertRaises(ValueError):
            u.validate(v)

    def test_bounds(self):
        y = np.zeros((7,len(u.FIELDS)))
        y[:,0] = -1.
        y[:,15] = -1.
        y[:,16] = 1.
        y[1,0] = 1.1
        self.assertEqual(u.summary(y)['range_break'],1)
