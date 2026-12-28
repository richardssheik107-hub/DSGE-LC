"""Synthetic original, surprise, announced and revoked dispatch ledgers."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_gate_rows as gate
from tests.test_lc_dispatch_advance_compare import announced, projected
from tests.test_lc_dispatch_defer_compare import allocate, sample, successors


def revoked(j, X, V):
    Z = [X[j].copy()]
    W = [v[:, :32].copy() for v in V[j:]]
    for v in W[:-1]:
        y = successors(Z[-1], allocate(Z[-1], v))[:, 1::2]
        Z.append(y.reshape(-1, 27))
    return Z, W


class GateRowsTests(TestCase):
    def check_rows(self, result, parent, target):
        scale = np.repeat(parent['q'], 8)
        self.assertEqual(tuple(result), gate.FIELDS)
        self.assertTrue(all(a.shape == scale.shape for a in result.values()))
        opening = np.repeat(parent['plant_stock'], 8) / scale
        np.testing.assert_allclose(result['b'], opening)
        np.testing.assert_allclose(result['loss'], .1 * opening)
        for label, field in (('gate', 'gate_out'), ('picked', 'picked'), ('flex', 'ds'),
                             ('q', 'q'), ('stock', 'plant_stock')):
            np.testing.assert_allclose(result[label], target[field] / scale)
        np.testing.assert_allclose(result['gate'], result['picked'] + result['flex'])
        np.testing.assert_allclose(result['stock'] - result['b'],
                                   result['q'] - result['gate'] - result['loss'], atol=1.e-14)

    def test_original_and_surprise_use_the_same_parent_and_keep_old_paid_pickups(self):
        for j in (1, 2):
            p, x, v, _, X, V = sample(j)
            parent = allocate(x[j - 1], v[j - 1])
            d = gate.rows(p.inner, x, v, j)
            s = gate.rows(p.inner, x, v, j, p, X, V)
            self.check_rows(d, parent, allocate(x[j], v[j]))
            self.check_rows(s, parent, allocate(X[0], V[0]))
            np.testing.assert_array_equal(s['b'], d['b'])
            np.testing.assert_allclose(s['picked'] - d['picked'], -.75 / np.repeat(parent['q'], 8))

    def test_announced_and_revoked_use_the_announced_parent(self):
        for j in (1, 2):
            p, x, v, X, V = announced(j)
            Z, W = revoked(j, X, V)
            parent = projected(X[j - 1], V[j - 1])
            a = gate.rows(p.inner, x, v, j, p, X, V)
            a0 = gate.rows(p.inner, x, v, j, p, X, V, Z, W)
            self.check_rows(a, parent, projected(X[j], V[j]))
            self.check_rows(a0, parent, allocate(Z[0], W[0]))
            np.testing.assert_array_equal(a['b'], a0['b'])
            np.testing.assert_array_equal(a['loss'], a0['loss'])
            scale = np.repeat(parent['q'], 8)
            move = np.resize([0., .25, .5625 * 4.4], 8 ** j)
            np.testing.assert_allclose(a0['picked'] - a['picked'], move / scale, atol=1.e-14)
            self.assertTrue(np.all(scale != x[j][:, 4]))

    def test_unmatched_revocation_or_bad_branch_fails_before_any_aggregation(self):
        p, x, v, X, V = announced(2)
        Z, W = revoked(2, X, V)
        Z[0][0, 18] += .01
        with self.assertRaisesRegex(ValueError, 'keeps the announced target'):
            gate.rows(p.inner, x, v, 2, p, X, V, Z, W)

        def corrupted(x, v):
            z = projected(x, v)
            if v.shape[1] == 33:
                z['gate_out'][:2] += [.01, -.01]
            return z

        p.allocation = corrupted
        with self.assertRaisesRegex(ValueError, 'physical balances'):
            gate.rows(p.inner, x, v, 2, p, X, V)
    def test_spliced_announced_parent_shock_is_rejected(self):
        p, x, v, X, V = announced(2)
        X[1][0, 3] += .1
        with self.assertRaisesRegex(ValueError, 'Same signed history'):
            gate.rows(p.inner, x, v, 2, p, X, V)
