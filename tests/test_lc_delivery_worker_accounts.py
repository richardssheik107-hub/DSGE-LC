"""Public funding checks must count pairs (including overlaps), not nodes."""
import unittest

import numpy as np

from scripts.lc_evidence import delivery_worker_accounts as f


class Accounts(unittest.TestCase):
    def test_union(self):
        assets = [np.array([[.1,1.,.2,1.,0.,1.]]) for _ in range(5)]
        assets[1] = np.array([[-.4,-.2,-.3,.1,-.3,1.]])
        flags = f.finance._summary([assets,assets],assets)
        overlap = {'financial':dict(collateral=1,wealth=1,both=1)}
        row = f.add([flags])
        f.check(row,overlap)
        self.assertEqual(row['totals']['wealth_failure_settlement_needed'],1)
        row['layers']['layer_1']['first_wealth_failure'] = 0
        with self.assertRaises(ValueError):
            f.check(row,overlap)

    def test_empty(self):
        f.check(f.add([]),{'financial':dict(collateral=0,wealth=0,both=0)})
        with self.assertRaisesRegex(ValueError,'Private archive'):
            f.release(f.ROOT)

    def test_rejections(self):
        z = dict(limit=1.,scan=dict(bad=dict(wealth=-.1)))
        q = dict(checks=[z,z])
        self.assertFalse(f.selected((None,q,'numerical')))
        self.assertFalse(f.selected((None,q,'other_checks')))
        z['limit'] = 1.e-12
        self.assertTrue(f.selected((None,q,'other_checks')))
        z['scan']['bad'] = dict(strict=-.1)
        self.assertFalse(f.selected((None,q,'other_checks')))
