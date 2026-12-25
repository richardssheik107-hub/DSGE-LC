import unittest
from copy import deepcopy
import numpy as np
from scripts.lc_evidence import live_release as a


class ReleaseTerms(unittest.TestCase):
    def test_iteration_with_unequal_marginal_values(self):
        m = np.arange(1.,9.)[None,:]
        t = np.column_stack([np.arange(1.,9.),np.zeros((8,7))])
        c = a.iterate([np.ones((1,8)),t],[m,np.full((8,8),.5)],np.ones(64))
        self.assertEqual(c[0][0,0],1.+(m**2).mean())
        self.assertEqual(c[0][0,-1],m.mean()*.5)
        self.assertEqual(c[1][-1,0],8.)
        self.assertEqual(len(c),3)

    def test_levels(self):
        b = a.validate(a.read(a.OUT))
        self.assertEqual(b['terms'],a.P['terms'])
        for r in b['runs']:
            for row in r['records']:
                self.assertLess(row['max_error'],a.T)
                self.assertEqual(row['layers'][-1]['terms'][:-1],[0.]*8)
                if r['mode']=='free':
                    self.assertLess(abs(row['root'][2]),a.T)
                if r['depth']==4 and row['tag']=='april_primary':
                    self.assertGreater(sum(row['root']),0)
                    self.assertEqual(row['layers'][0]['hurry'],0)

    def test_altered_ledger(self):
        q = deepcopy(a.read(a.OUT))
        q['runs'][-1]['records'][0]['root'][0] += .001
        with self.assertRaises(AssertionError):
            a.validate(q)
