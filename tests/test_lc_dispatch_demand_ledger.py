"""Small synthetic #641 worker contrasts, including terminal sign controls."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence.dispatch_demand_ledger import ledger


def account(*rows):
    x = np.zeros((len(rows), 27))
    x[:, 11], w, h, c, q = np.asarray(rows, dtype=float).T
    z = dict(w=w, nw=h, bond_price=q, consumption=np.ones((len(x), 4)),
             next_bonds=np.zeros((len(x), 4)))
    z['consumption'][:, 0] = c
    z['next_bonds'][:, 0] = (x[:, 11]+w*h-c)/q
    return x, z


class DemandLedger(unittest.TestCase):
    def setUp(self):
        self.t = SimpleNamespace(m=SimpleNamespace(p=SimpleNamespace(debt_floors=(-.5, -.5, -.5))))

    def test_all_columns_and_common_midpoint_units(self):
        low = account((.1, 1.2, .8, 1., .95))
        high = account((.06, 1.05, .96, 1.04, .91))
        values, error = ledger(self.t, *low, *high)
        b0, b1 = .06/.95, .028/.91
        expected = [np.log(1.05/1.2), np.log(.96/.8), np.log(1.04), b1-b0,
                    -.04/.93, -.15*.88/.93, .16*1.125/.93, -.04/.93,
                    (b0+b1)*.02/.93, b0+.5]
        self.assertEqual(values.shape, (1, 10))
        assert_allclose(values[0], expected, rtol=0., atol=1.e-14)
        self.assertIs(type(error), float)
        self.assertLess(error, 1.e-14)

    def test_signed_debt_no_log_and_swap(self):
        low = account((-.25, 1., 1., 1., .8), (0., 1., 1., 1., 1.))
        high = account((-.25, 1., 1., 1., 1.2), (0., 1., 1., 1.1, 1.))
        a, _ = ledger(self.t, *low, *high)
        b, _ = ledger(self.t, *high, *low)
        assert_allclose(a[:, :9], -b[:, :9], atol=1.e-15)
        assert_allclose(b[:, 9]-a[:, 9], a[:, 3], atol=1.e-15)
        self.assertGreater(a[0, 8], 0.)
        self.assertAlmostEqual(a[0, 8], a[0, 3])
        self.assertAlmostEqual(a[1, 7], -.1)

    def test_two_layers_accumulate_using_the_next_price(self):
        low = account((.02, 1., 1., 1., 1.))
        high = account((.02, 1.1, 1., .98, .8))
        before, _ = ledger(self.t, *low, *high)
        left = account(*[(.02, 1., 1., 1., q) for q in (.9, 1.1)])
        right = account(*[(.175, 1., 1.1, .99, q) for q in (1.1, 1.3)])
        later, _ = ledger(self.t, *left, *right)
        previous = before[0, 5:9].sum()/np.array([1., 1.2])
        assert_allclose(later[:, 4], previous, atol=1.e-14)
        assert_allclose(later[:, 3], previous+later[:, 5:9].sum(1), atol=1.e-14)

    def test_budget_errors_cannot_cancel_within_or_across_signs(self):
        rows = [(0., 1., 1., 1., 1.)]*2
        low, high = account(*rows), account(*rows)
        for data in (low, high):
            data[1]['next_bonds'][:, 0] += [2.e-10, -2.e-10]
        with self.assertRaisesRegex(ValueError, 'budgets'):
            ledger(self.t, *low, *high)

    def test_require_strict_floor_on_each_side(self):
        ok = account((0., 1., 1., 1., 1.))
        for c in (1.5, 1.51):
            bad = account((0., 1., 1., c, 1.))
            for a, b in ((ok, bad), (bad, ok)):
                with self.assertRaisesRegex(ValueError, 'Strict worker'):
                    ledger(self.t, *a, *b)
        tight = account((0., 1., 1., 1.5-1.e-12, 1.))
        values, _ = ledger(self.t, *tight, *ok)
        self.assertTrue(0. < values[0, 9] < 1.e-10)

    def test_no_broadcast_missing_rows_or_nonfinite_inputs(self):
        good = account((0., 1., 1., 1., 1.))
        x, z = good
        invalid = [(x[:, :-1], z), (x[:0], z), (x, dict(z, nw=np.array([0.]))),
                   (x, dict(z, w=np.array([np.nan]))), (x, dict(z, bond_price=np.ones((1, 1)))),
                   (x, dict(z, consumption=np.ones((1, 3)))), (x, dict(z, next_bonds=np.ones((2, 4))))]
        for state, decision in invalid:
            with self.assertRaises(ValueError):
                ledger(self.t, *good, state, decision)
