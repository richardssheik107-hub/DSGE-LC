import unittest

import numpy as np

from scripts.lc_evidence import reserved_matching as rm
from scripts.lc_evidence.record import read


class TestReservedMatching(unittest.TestCase):
    def test_dispatch_bound_without_an_order_cap(self):
        q = np.ones(5)
        s = np.array([.5, .7, 1.1, .6])
        def bound(target):
            return rm.exact_clock(q, s, 1., .5, 0., .1, None, target)['value']
        # 0.7 + 1.1 must not exceed 1 + twice the free stock in the prior month.
        self.assertAlmostEqual(bound('free'), .4)
        self.assertAlmostEqual(max(rm.required_free(q[1:], s, 1., .5)), .4)
        z = 1-1.2/1.8
        self.assertAlmostEqual(bound('peak'), z)
        self.assertAlmostEqual(bound('symmetric'), z)
        self.assertAlmostEqual(bound('joint'), z/(2-z))

    def test_zero_advance_loses_all_prebuilt_stock(self):
        q = np.ones(5)
        s = np.array([.35, .4, .25, .5])
        for late in (0., .5):
            for ceiling in (0., None):
                res = rm.exact_clock(q, s, .99, 0., late, .2, ceiling, 'peak')
                self.assertAlmostEqual(res['value'], .6)
                res = rm.exact_clock(q, s, .99, 0., late, .2, ceiling, 'mass')
                self.assertAlmostEqual(res['value'], 1-.8/s.sum())

    def test_lagged_order_and_output_clock(self):
        q = np.array([1.2, 1., .8, 1., .9])
        a = .99
        # At 100% late, the new order cannot manufacture current stock.
        s = .2*q[:-1]/a
        self.assertAlmostEqual(rm.exact_clock(q, s, a, .5, 1., 0., .4, 'peak')['value'], 0.)
        first = rm.exact_clock(q, s, a, .5, 0., 0., .4, 'peak')['value']
        self.assertAlmostEqual(first, max(1-q[1:]/q[:-1]))
        scaled = rm.exact_clock(q*1e5, s*1e5, a, .5, 0., 0., .4, 'peak')['value']
        self.assertAlmostEqual(first, scaled)

    def test_all_maturity_cash_and_loss(self):
        # With constant production, two outstanding cohorts at their contractual
        # upper bound cover 0.2/0.99 + 0.2/(0.99**2); free stock covers the rest.
        q, s = np.ones(7), np.full(6, .5)
        for h in (1, 2):
            cert = rm.flexible_horizon(q, s, .99, .5, h, .4)
            self.assertAlmostEqual(cert['value'], .5-.2*sum(.99**-j for j in range(1, h+1)))
        self.assertAlmostEqual(rm.flexible_horizon(q, s, .99, .5, 1, None)['value'], 0.)

    def test_no_double_booking_with_free_delivery_dates(self):
        q, s = np.ones(8), np.array([.6, .6, 1.5, 1.5, 1.5, .9])
        # At t=2 the next two shipments total 2. The max two-month pool is 1.
        # A separate cap of .1 per order leaves at most .1 preproduced in two months.
        lower = rm.flexible_horizon(q, s, 1., .5, 2, None)['value']
        self.assertGreaterEqual(lower, .5-1e-10)
        self.assertAlmostEqual(rm.flexible_horizon(q, s, 1., .5, 2, .1)['value'], 1.4)
        with self.assertRaises(ValueError):
            rm.flexible_horizon(q[-len(s):], s, .99, .5, 2, .1)

    def test_registered_failures_and_support(self):
        rec = rm.validate(read(rm.OUT))
        self.assertFalse(rec['envelope']['sustained'])
        self.assertEqual(rec['timing_count']+rec['extended_count'], 518)
        self.assertTrue(all(not t['matched'] for v in rec['grid'] for t in v['cases']))
        for row in rec['alignment']:
            if row['n'] == 27:
                for ref, bound in zip(row['cases'][:2], row['guards'], strict=True):
                    self.assertAlmostEqual(ref['peak'], bound['peak'])
                    self.assertAlmostEqual(ref['joint'], bound['joint'])
        self.assertEqual([v['first'] for v in rec['extension']], [5, 3, 3, 2]*2)
        self.assertEqual([v['first'] for v in rec['supplement']['extension']], [None, 4]*2)
