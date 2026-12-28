"""Synthetic #666 checks using the original installed model and unsolved controls."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_revoke_audit as revoke
from tests.test_lc_dispatch_roll_root import case


@contextmanager
def forest(j):
    with case('both', 5) as (inner, states, controls, _):
        inner.adjust = 1.
        states, controls = states[:2], controls[:2]
        for i in range(1, 4):
            z = inner.allocation(states[i], controls[i])
            states.append(inner.move(states[i], z).reshape(-1, 27))
            controls.append(np.repeat(controls[i], 8, axis=0))
        start = states[j].copy()
        lower = start.copy()
        p = inner.m.p
        lower[:, 3] -= 2. * p.shock_scales[3] * sum(p.shock_persistence[3] ** i for i in range(j + 1))
        yield SimpleNamespace(inner=inner, lower=lower, start=start, j=j), states[j:], controls[j:]


class RevokeAuditTests(TestCase):
    def test_all_dynamic_and_terminal_addresses_from_both_registered_targets(self):
        for j in (1, 2):
            with self.subTest(j=j), forest(j) as (problem, X, V):
                originals = [a.copy() for a in (*X, *V)]
                maxima, minima, branches, counts = revoke.audit(problem, X, V)
                parents = (8 ** 4 - 8 ** j) // 7
                self.assertEqual(branches['parents'], parents)
                self.assertEqual(branches['edges'], parents * 32)
                self.assertEqual(counts['terminal_nodes'], 4 * 8 ** 4)
                self.assertEqual(counts['roots'], 8 ** j)
                for name in ('initial', 'transition', 'revoke_booked_delivery', 'defer_box',
                             'defer_pickup', 'defer_credit', 'fold_raw', 'fold_scaled', 'leaf_match'):
                    self.assertLess(maxima[name], 1.e-11, name)
                self.assertGreater(maxima['raw'], 1.e-8)  # These controls were not solved.
                self.assertIn('collateral', minima)
                self.assertNotIn('defer_kkt', maxima)
                for a, original in zip((*X, *V), originals, strict=True):
                    np.testing.assert_array_equal(a, original)

    def test_rejects_moving_the_target_or_retaining_a_deferral_coordinate(self):
        with forest(2) as (problem, X, V):
            shifted = X[0].copy()
            shifted[0, 18] += .1
            with self.assertRaisesRegex(ValueError, 'Fixed announced target state'):
                revoke.audit(problem, [shifted, *X[1:]], V)
            backlog = np.column_stack((X[1], np.zeros(len(X[1]))))
            with self.assertRaisesRegex(ValueError, 'Complete real signed forest'):
                revoke.audit(problem, [X[0], backlog, *X[2:]], V)
            choice = np.column_stack((V[0], np.zeros(len(V[0]))))
            with self.assertRaisesRegex(ValueError, 'Complete real signed forest'):
                revoke.audit(problem, X, [choice, *V[1:]])

    def test_keeps_signed_transition_and_terminal_checks_when_a_saved_link_is_wrong(self):
        with forest(2) as (problem, X, V):
            broken_leaf = X[-1].copy()
            broken_leaf[0, 18] += .01
            maxima, _, _, counts = revoke.audit(problem, [*X[:-1], broken_leaf], V)
            self.assertAlmostEqual(maxima['transition'], .01)
            self.assertAlmostEqual(maxima['stock_link'], .01)
            self.assertEqual(counts['terminal_nodes'], 16384)
