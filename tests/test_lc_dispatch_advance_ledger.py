"""Synthetic #665 ledger, including a changed parent and both delayed order cohorts."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_advance_ledger as ledger
from scripts.lc_evidence import dispatch_advance_compare as compare
from tests.test_lc_dispatch_advance_compare import announced, projected, successors


def allocation(x, v):
    """Rebuild the #664 synthetic level example with the original 0.99 survival."""
    z = projected(x, v)
    reserve = z['due_next']*.25/.99
    z['client'] = z['earmarked'] = reserve*.5
    z['plant_stock'] = z['inv']+z['held']+reserve
    z['batch_new'] = .75*z['due']+reserve+z['backlog']-z['defer']
    z['unassigned'] = z['inv']+z['ds']-.99*x[:, 18]
    z['q'] = q = z['batch_new']+z['unassigned']
    z['toll'] = .5*z['batch_new']
    z['own'] = q-z['toll']
    z['q_sc'], z['q_mica'], z['q_salt'] = .3*q, .2*q, .5*q
    old = x[:, 18]+z['held_old']+.25*x[:, 19]/.99
    z['gate_out'] = q+.99*old-z['plant_stock']
    z['picked'] = z['gate_out']-z['ds']
    return z


def example(j=2):
    p, x, v, X, V = announced(j)
    p.m.loss = .99
    p.inner.allocation = p.allocation = allocation
    V[j+1][:, 0] += np.arange(len(V[j+1]))%8*.025
    for states, choices in ((x, v), (X, V)):
        for i, u in enumerate(choices[:-1]):
            z = allocation(states[i], u)
            y = successors(states[i], z)[:, 1::2].reshape(-1, 27)
            if u.shape[1] == 33:
                y = np.column_stack((y, np.repeat(z['defer'], 8)))
            states[i+1] = y
    return compare.paths(p, x, v, X, V)[2]


class Ledger(unittest.TestCase):
    def test_physical_totals_and_separate_market_denominators(self):
        for j in (1, 2):
            table = example(j)
            self.assertTrue((table['new_scale'] != 1.).all())
            self.assertTrue((table['prev_move'] == 0.).all() if j == 1 else (table['prev_move'] > 0.).all())
            errors = ledger.audit(table)
            self.assertLess(max(errors.values()), 1.e-13)
            self.assertGreaterEqual(min(errors.values()), 0.)
            json.dumps(errors, allow_nan=False)

    def test_deferral_can_be_fully_repaid_while_pickups_still_change(self):
        table = example()
        np.testing.assert_array_equal(table['defer'], table['next_backlog'])
        net = table['picked']+table['next_picked']
        self.assertTrue((net > 0.).all())
        table['next_backlog'] *= .99
        self.assertAlmostEqual(ledger.audit(table)['reversal'], .01*table['defer'].max())

    def test_no_offsetting_across_branches_or_quantity_columns(self):
        table = example()
        for key in ledger.REQUIRED:
            with self.subTest(key=key):
                changed = table[key].copy()
                changed[:2] += [.012, -.012]
                result = ledger.audit(dict(table, **{key: changed}))
                self.assertGreater(max(result.values()), 1.e-6)

    def test_old_denominator_substitution_fails(self):
        table = example()
        table['new_ratio'] *= table['new_scale']
        self.assertGreater(ledger.audit(table)['change_ratio'], 1.e-6)

    def test_unaligned_or_invalid_columns_and_missing_amount(self):
        table = example(1)
        for value in (np.zeros((1, 8)), np.full(8, np.inf), np.zeros(8, complex)):
            with self.assertRaises(ValueError):
                ledger.audit(dict(table, c=value))
        with self.assertRaises(ValueError):
            ledger.audit(dict(table, new_scale=np.zeros(8)))
        del table['prev_move']
        with self.assertRaises(ValueError):
            ledger.audit(table)


if __name__ == '__main__':
    unittest.main()
