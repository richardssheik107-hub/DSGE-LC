"""Synthetic announced histories and ordinary continuations after withdrawal."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_revoke_compare as compare
from tests.test_lc_dispatch_advance_compare import announced, successors


def revoked(j, change=True):
    p, x, v, X, V = announced(j, change)
    W = [u[:, :32].copy() for u in V[j:]]
    if change:
        W[0][:, :5] += [-.25, .14, -.06, -.03, .09]
        W[1][:, 0] += .03
    Z = [X[j].copy()]
    for u in W[:-1]:
        z = p.inner.allocation(Z[-1], u)
        Z.append(successors(Z[-1], z)[:, 1::2].reshape(-1, 27))
    return p, x, v, X, V, Z, W


class RevokeCompare(unittest.TestCase):
    def test_full_prefix_and_native_market_path_for_each_target(self):
        for j in (1, 2):
            args = revoked(j)
            p, x, v, X, V, Z, W = args
            baseline, offered, policy = compare.advance.paths(p, x, v, X, V)
            expected, flows = compare.advance.market.path(p.inner, [*X[:j], *Z], [*V[:j], *W], j)
            before, after, table = compare.paths(*args)
            np.testing.assert_array_equal(before, baseline)
            np.testing.assert_array_equal(after, expected[0])
            self.assertFalse(np.array_equal(after, offered))
            self.assertEqual(tuple(table), compare.KEYS+compare.EXTRA)
            for k in compare.PREV:
                np.testing.assert_array_equal(table[k], policy[k])
            self.assertTrue(np.any(policy['defer'] > 0.))
            for k in ('defer', 'backlog', 'next_defer', 'next_backlog'):
                np.testing.assert_array_equal(table[k], np.zeros(8**j))
            np.testing.assert_array_equal(table['new_ratio'], flows['physical'])
            np.testing.assert_allclose(table['picked'], .65625*table['prev_c']+
                                       (.25+.9*.09375)*table['prev_move'])
            np.testing.assert_allclose(table['picked']-policy['picked'], policy['defer'], atol=1.e-14)
            np.testing.assert_allclose(table['stock_change'],
                                       flows['physical']*table['new_scale']-table['old_ratio'])
            self.assertEqual((Z[1].shape[1], W[0].shape[1]), (27, 32))

    def test_no_change_and_no_retrospective_optimality_test(self):
        args = revoked(2, False)
        def forbidden(*args):
            raise AssertionError('Pre-news Euler equations must not be imposed')
        args[0].inner.equations = args[0].equations = forbidden
        before, after, table = compare.paths(*args)
        np.testing.assert_array_equal(before, after)
        for k in compare.KEYS:
            np.testing.assert_array_equal(table[k], np.zeros(64))

    def test_spliced_target_or_remote_child_rejected_even_in_nonflow_columns(self):
        for i, col in ((0, 14), (0, 25), (1, 3), (2, 12), (3, 23)):
            args = revoked(1)
            args[5][i][-1, col] += 1.e-4
            with self.subTest(layer=i, col=col), self.assertRaises(ValueError):
                compare.paths(*args)

    def test_no_option_or_carried_coordinate_in_native_continuation(self):
        for pos, layer in ((5, 1), (6, 0)):
            args = revoked(2)
            a = args[pos][layer]
            args[pos][layer] = np.column_stack((a, np.zeros(len(a))))
            with self.assertRaises(ValueError):
                compare.paths(*args)

    def test_nonzero_hidden_quantity_is_not_masked_by_the_ledger_view(self):
        args = revoked(1)
        t = args[0].inner
        allocate = t.allocation
        args[6][0][:, 31] = 1.
        def changed(x, v):
            z = allocate(x, v)
            if np.all(v[:, 31] == 1.):
                z['defer'][0] = .01
            return z
        t.allocation = changed
        with self.assertRaisesRegex(ValueError, 'Withdrawal'):
            compare.paths(*args)


if __name__ == '__main__':
    unittest.main()
