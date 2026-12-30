"""Common material without a new market fit."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import dispatch_dual_pool as m


class StorageAtZero(unittest.TestCase):
    def test_discount_and_equal_weight(self):
        c = np.ones(m.N)
        mu = np.ones(m.N)
        self.assertAlmostEqual(float(m.marginal(mu,c,.99,.99)[0]),-.0199)
        mu[8] += 8.
        base = m.marginal(mu,c,.99,.99)
        self.assertAlmostEqual(float(base[0]),.9602)
        c[8] *= 3.
        z = m.marginal(mu,c,.99,.99)
        self.assertAlmostEqual(float(z[0]),-.0199)
        self.assertLess(base[8],z[8])

    def test_profitable_move_has_cash_lower_bound(self):
        use = np.ones(m.N)
        c = use.copy()
        R = 4.*use
        R[1:9] *= 1.1
        gap = m.marginal(.25*R,c,.99,.99)[0]-.02
        y = m.witness(0,use,R,c,.99,.99,.02,.05,gap)
        self.assertGreater(y['gain'],y['bound'])
        self.assertGreater(y['fraction'],0.)
        self.assertEqual(y['parent_depth'],0)
        with self.assertRaises(ValueError):
            m.witness(0,use,R,c,.99,.99,.02,.05,-gap)

    def test_all_signed_cases_no_reclassification(self):
        b = m.read(m.PUBLIC)
        self.assertTrue(m.verify(b))
        self.assertEqual(b['summary']['failed_nodes'],[4,12,150,2026])
        self.assertEqual(b['summary']['failed_trees'],38)
        for field in ('failed_trees','positive_witnesses','slack','raw','required','state'):
            a = deepcopy(b)
            a['summary'][field] = 999
            with self.assertRaises(ValueError):
                m.verify(a)


if __name__=='__main__':
    unittest.main()
