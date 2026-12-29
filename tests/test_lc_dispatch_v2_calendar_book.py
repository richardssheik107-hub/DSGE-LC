import unittest
import numpy as np
from scripts.lc_evidence import dispatch_v2_calendar_book as book


class BookChecks(unittest.TestCase):
    def fixture(self):
        z = np.zeros((176,2,73,len(book.rows.BOOK)))
        idx = book.rows.BOOK.index
        z[...,idx('layer')] = np.repeat([0.,1.,2.],[1,8,64])
        for k in ('limit','eligible_F','collateral_slack','child_slack'):
            z[...,idx(k)] = 1.
        return z

    def test_reject_bad_census(self):
        z = self.fixture()
        self.assertTrue(book.passed(book.certify(z)))
        with self.assertRaises(ValueError):
            book.certify(z[:,:1])
        z[-1,1,-1,book.rows.BOOK.index('layer')] = 3
        with self.assertRaises(ValueError):
            book.certify(z)

    def test_extra_deviation_on_last_signed_node(self):
        z = self.fixture()
        i = book.rows.BOOK.index
        for k in ('d2_I','kkt_I','vertex_I','owner_out','support_out_I'):
            z[-1,1,-1,i(k)] = 1.
        self.assertFalse(book.passed(book.certify(z)))
        z[-1,1,-1,i('support_out_I')] = 0.
        with self.assertRaises(ValueError):
            book.certify(z)

    def test_slack_and_budget(self):
        for k,v in (('payment_error',1.e-5),('child_slack',0.),('interior_near',2.e-8)):
            z = self.fixture()
            z[0,1,0,book.rows.BOOK.index(k)] = v
            self.assertFalse(book.passed(book.certify(z)))
