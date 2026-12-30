"""Independent corner checks for free flexible quantity and quote conditioning."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_release as study


class Release(unittest.TestCase):
    row = np.array([1.,.376,.4,.4,.62,.2,.02,.03,.12,.352,.6])

    def test_cross_check_ledger(self):
        pair,error = study.receipts(self.row,np.array([[.96,.9],[1.05,1.]]))
        # X=.4+.03-.06. The original reserve permits a full paid stock.
        np.testing.assert_allclose(pair,[[.716,.37],[.716,.37]],atol=1.e-12)
        self.assertLess(error,study.E)

    def test_cap_binds(self):
        pair,error = study.receipts(self.row,np.array([[.96,.35],[1.05,.4]]))
        # The stock upper bound binds. Increasing W further would drive I negative.
        np.testing.assert_allclose(pair,[[.896,.39],[.936,.37]],atol=1.e-12)
        self.assertLess(error,study.E)

    def test_bad_stock_identity(self):
        with self.assertRaises(ValueError):
            study.receipts(self.row+.01,np.ones((2,2)))

    def test_joint_spot(self):
        self.assertIsNone(study.ceiling([.05,.051],.025))
        self.assertEqual(study.ceiling([.024,.03],.025),.03)
        self.assertEqual(study.ceiling([.02,.09],.025),.025+study.B)
        self.assertIsNone(study.ceiling([.023,.021],.025))

    def test_no_eligible_price(self):
        self.assertEqual(study.report([]),dict(nodes=0,parents=0,steps=None))

    def test_two_addresses_are_not_two_parents(self):
        costs = np.array([.2,.1,-.1])
        v = np.broadcast_to(costs,(2,3,3)).copy()
        r = study.report([dict(j=i,margins=v) for i in [8,9]])
        self.assertEqual(r['parents'],1)
        self.assertEqual(r['steps']['fixed']['immediate']['left'],[2,2,0])
        v[1,1,0] = -.1
        with self.assertRaises(ValueError):
            study.report([dict(j=1,margins=v)])

    def test_public(self):
        self.assertEqual(len(study.verify(study.read(study.PUBLIC))),4)
