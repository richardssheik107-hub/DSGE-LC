import unittest
import numpy as np

from scripts.lc_evidence import dispatch_industry_receipt_cash as cash


def exercise(amount=.1,q=1.,mass=1.,cap=1.):
    limits = np.ones(9)
    limits[2] = cap
    return cash.check(q,1.e-8,amount,.5,[-.2,-.3,-.1],limits,
                      np.ones(8)/8,np.full(8,mass),1.,1.)


class ReceiptTests(unittest.TestCase):
    def test_binding(self):
        r = exercise(mass=.9)
        self.assertTrue(r['forced'] and r['sign'] and r['fixed'])
        self.assertAlmostEqual(r['first_min'],.2,places=7)

    def test_one_successor(self):
        r = exercise(mass=.9,cap=.001)
        self.assertTrue(r['current'] and not r['fixed'])

    def test_no_credit(self):
        r = exercise(amount=-.3)
        self.assertFalse(r['positive'] or r['broad'] or r['fixed'])

    def test_interior(self):
        r = exercise(mass=1.)
        self.assertTrue(r['fixed'] and not r['forced'])

    def test_old_kernel_sign(self):
        r = exercise(mass=1.2)
        self.assertTrue(r['broad'] and not r['fixed'])
