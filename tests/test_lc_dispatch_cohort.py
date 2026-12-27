import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from scripts.lc_evidence import dispatch_cohort as cohort
from tests.lc_live_highs import setUpModule  # Isolate the process-wide HiGHS scheduler.


def one_thread(*args, options, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning,
                                message='Unrecognized options detected: .*threads.*')
        return linprog(*args, options=dict(options, threads=1), **kwargs)


class CohortTests(unittest.TestCase):
    def setUp(self):
        solver = patch.object(cohort, 'linprog', side_effect=one_thread)
        solver.start()
        self.addCleanup(solver.stop)

    def assert_fits(self, report, *, up, down, both):
        self.assertEqual(report['physical_slack_status'], 'zero')
        self.assertLessEqual(report['peak_check'], 1.e-8)
        self.assertEqual(set(report['fits']), {'up', 'down', 'both'})
        np.testing.assert_allclose([report['fits'][name] for name in ('up', 'down', 'both')],
                                   [up, down, both], atol=1.e-10, rtol=0.)

    def test_fixed_cohorts_have_analytical_flexible_flow_and_loss(self):
        q = np.array([15., 16.])
        plant = np.array([20., 21., 22.])
        orders = np.array([4., 8., 12., 16.])
        held = np.array([.375, .75, 1.125])
        # The three due lots are 7, 11 and 15. The first two pickups are
        # 7-.75+.99*.375 and 11-1.125+.99*.75; only the old held lot loses 1%.
        reserved = np.array([175., 275., 375.]) / 99.
        expected = np.array([7.17875, 4.1725])
        free, receipts = cohort.ledger(q, plant, orders, held, False)
        np.testing.assert_allclose(free, plant-held-reserved, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(receipts, expected, atol=1.e-12, rtol=0.)
        benchmark = expected * np.array([.5, 2.])
        report = cohort.evaluate((q, plant, benchmark), [[c] for c in orders], 'earliest', False, True)
        self.assert_fits(report, up=1., down=.5, both=1.)

    def test_titles_restore_same_physical_stock_and_cancel_paid_timing(self):
        q = np.array([15., 16.])
        plant = np.array([20., 21., 22.])
        orders = np.array([4., 8., 12., 16.])
        held = np.array([.375, .75, 1.125])
        reserve = np.array([175., 275., 375.]) / 99.
        owned = plant - held - .5*reserve
        physical = cohort.ledger(q, plant, orders, held, False)
        for carry in (held, np.array([.125, .25, 1.5])):
            converted = cohort.ledger(q, owned, orders, carry, True)
            for reported, expected in zip(converted, physical, strict=True):
                np.testing.assert_allclose(reported, expected, atol=1.e-12, rtol=0.)
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                report = cohort.evaluate((q, owned, np.array([7.17875, 4.1725])),
                                         [[c] for c in orders], 'latest', True, fixed)
                self.assert_fits(report, up=0., down=0., both=0.)

    def test_earliest_and_latest_order_snapshots_imply_opposite_adjustments(self):
        data = (np.full(2, 10.1), np.full(3, 10.), np.full(2, 5.))
        snapshots = [[4., 8.] for _ in range(4)]
        # Constant cohort C leaves receipts 10 - 3197*C/3200.
        earliest = cohort.evaluate(data, snapshots, 'earliest', False, True)
        latest = cohort.evaluate(data, snapshots, 'latest', False, True)
        self.assert_fits(earliest, up=.20075, down=0., both=.20075)
        self.assert_fits(latest, up=0., down=.5985, both=.5985)
        envelope = cohort.evaluate(data, snapshots, 'envelope', False, False)
        self.assert_fits(envelope, up=0., down=0., both=0.)
        self.assertEqual(envelope['intervals'], dict(above=0, below=0, overlap=2, uncertain=0))

    def test_stock_and_receipt_conflicts_are_physical(self):
        orders = np.full(4, 8.)
        snapshots = [[c] for c in orders]
        held = np.zeros(3)
        flex = np.full(2, 5.)
        # The last reserve alone is 200/99. Removing the flexible-sales
        # target cannot close a physical stock of 1.5 behind this reserve.
        q = np.full(2, 20.)
        stock = np.array([10., 10., 1.5])
        free, receipts = cohort.ledger(q, stock, orders, held, False)
        self.assertGreater(min(free[:-1]), 0.)
        self.assertAlmostEqual(free[-1], 1.5 - 200./99., places=12)
        self.assertGreater(min(receipts), 0.)
        conflict = cohort.evaluate((q, stock, flex), snapshots, 'earliest', False, False)
        self.assertEqual(conflict['physical_slack_status'], 'positive')
        self.assertNotIn('fits', conflict)
        # With customer-owned reserve excluded, the same survey levels can
        # cover the plant's half. This is a different measurement convention.
        titled = cohort.evaluate((q, stock, flex), snapshots, 'earliest', True, True)
        self.assertEqual(titled['physical_slack_status'], 'zero')

        q, stock = np.full(2, 1.), np.full(3, 10.)
        free, receipts = cohort.ledger(q, stock, orders, held, False)
        self.assertGreater(min(free), 0.)
        np.testing.assert_allclose(receipts, [-7.1, -7.1], atol=1.e-12, rtol=0.)
        conflict = cohort.evaluate((q, stock, flex), snapshots, 'latest', False, False)
        self.assertEqual(conflict['physical_slack_status'], 'positive')
        self.assertNotIn('fits', conflict)
