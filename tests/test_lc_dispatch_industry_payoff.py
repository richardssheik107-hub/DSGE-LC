"""Synthetic checks for the two conditional payoff axes and old-book receipts."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_industry_payoff as src
from tests.test_lc_dispatch_industry_roll_anchor import fixture


def _ledger(t, starts, j):
    q = src.anchor._audit_layers(t, t.X, t.V, starts, 1, (j,))[j]
    return json.loads(json.dumps(q, default=lambda a: a.tolist()))


def _audit(t, starts, old, j):
    with patch.object(src.ref.original, 'freeze', return_value={'starts': starts}):
        return src._audit(t, t.X, t.V, {'sign': 1}, j, 0, old)


class PayoffTests(unittest.TestCase):
    def test_reordered_branches_cannot_replace_same_address_weights(self):
        t, starts = fixture()
        old = _ledger(t, starts, 1)
        old['weights'][1] = list(np.linspace(0., 1., 8)/4.)
        with self.assertRaisesRegex(ValueError, 'Same #877 address and weights'):
            _audit(t, starts, old, 1)
        old = _ledger(t, starts, 1)
        old['checks']['signs']['1']['next_native_count'] -= 1
        with self.assertRaisesRegex(ValueError, 'paired roots'):
            _audit(t, starts, old, 1)

    def test_weighted_settlement_reads_the_whole_unchanged_leaf(self):
        t, starts = fixture()
        original = t.allocation
        branches = t.m.eps[1::2, 0]
        inverse = 1./(1.+.4*branches)
        wanted = inverse/inverse.sum()
        tilt = wanted@branches

        def allocate(x, v):
            u = v.copy()
            u[:, 4] = np.log(x[:, 16]+.2*(x[:, 0]-tilt))
            u[:, 10] = np.log(1.+.4*x[:, 0])
            return original(x, u)

        t.allocation = allocate
        t.X = src.ref.control.arrival.b.states(t, t.V)
        for j in (1, 2):
            old = _ledger(t, starts, j)
            q = _audit(t, starts, old, j)
            self.assertEqual(q['P3'].shape, (8**j, 8, 8))
            self.assertEqual(q['w2'].shape, q['P3'].shape)
            assert_allclose(q['w2'], np.broadcast_to(wanted, q['P3'].shape))
            assert_allclose(q['P3'], q['F2'][:, :, None]+.2*(branches-tilt))
            assert_allclose(q['F2'], (q['P3']*q['w2']).sum(2))
            assert_allclose(q['H1'], (q['F2']*q['weights']).sum(1))
        t.V[4][:, 5] = 10.
        assert_allclose(_audit(t, starts, old, 2)['P3'], q['P3'])

    def test_inconsistent_native_payoffs_fail_even_if_old_ledger_fixed(self):
        t, starts = fixture()
        old = _ledger(t, starts, 2)
        original = t.allocation

        def allocate(x, v):
            z = original(x, v)
            if len(x) == 16384:
                z['spot'][0] *= 1.01
            return z

        t.allocation = allocate
        with self.assertRaisesRegex(ValueError, 'Original #877 valuation'):
            _audit(t, starts, old, 2)


if __name__ == '__main__':
    unittest.main()
