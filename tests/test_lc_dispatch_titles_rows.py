"""#668. Synthetic paths with changing orders and parent output."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_titles_rows as titles
from tests.test_lc_dispatch_advance_compare import announced
from tests.test_lc_dispatch_defer_compare import allocate, sample, successors


def arms(j):
    p, x, v, _, S, U = sample(j)
    a, d, b, X, V = announced(j)
    # The two fixtures use identical baseline controls but separate model objects.
    for left, right in zip(x+v, d+b, strict=True):
        assert_array_equal(left, right)
    a.inner, a.m = p.inner, p.m
    Z, W = [X[j].copy()], [y[:, :32].copy() for y in V[j:]]
    W[0][:, :3] += [.3, .1, -.05]
    for u in W[:-1]:
        Z.append(successors(Z[-1], allocate(Z[-1], u))[:, 1::2].reshape(-1, 27))
    D = (p.inner, x, v, j)
    A = (*D, a, X, V)
    return D, (*D, p, S, U), A, (*A, Z, W)


def expected(z):
    gross = z['plant_stock']
    seller = gross-z['held']-z['client']
    return np.column_stack((gross, gross-z['held'], seller, seller-z['earmarked']))


class TitleRows(unittest.TestCase):
    def test_all_arms_use_their_own_parent_and_common_column_order(self):
        for j in (1, 2):
            D, S, A, A0 = arms(j)
            t, x, v, _ = D
            original = t.allocation(x[j-1], v[j-1])
            announced_parent = A[4].allocation(A[5][j-1], A[6][j-1])
            self.assertTrue((original['q'] != announced_parent['q']).all())
            for name, args, parent, target in (
                ('D', D, original, t.allocation(x[j], v[j])),
                ('S', S, original, S[4].allocation(S[5][0], S[6][0])),
                ('A', A, announced_parent, A[4].allocation(A[5][j], A[6][j])),
                ('A0', A0, announced_parent, t.allocation(A0[7][0], A0[8][0]))):
                with self.subTest(j=j, name=name):
                    prior, current = titles.rows(*args)
                    scale = np.repeat(parent['q'], 8)[:, None]
                    self.assertEqual(current.shape, (8**j, 4))
                    assert_allclose(prior, np.repeat(expected(parent), 8, axis=0)/scale, atol=1.e-14)
                    assert_allclose(current, expected(target)/scale, atol=1.e-14)
                    assert_allclose(current[:, 0]-prior[:, 0],
                                    (target['q']-target['gate_out'])/scale[:, 0]-.1*prior[:, 0],
                                    atol=1.e-14)
            assert_array_equal(titles.rows(*D)[0], titles.rows(*S)[0])
            assert_array_equal(titles.rows(*A)[0], titles.rows(*A0)[0])

    def test_free_face_has_no_artificial_floor(self):
        for free in (0., -1.e-12):
            t, x, v, j = arms(1)[0]
            v[j][:, 2] = free
            v[j][:, 1] += 2.
            x[j+1] = successors(x[j], allocate(x[j], v[j]))[:, 1::2].reshape(-1, 27)
            _, current = titles.rows(t, x, v, j)
            assert_array_equal(current[:, 3], free/x[j][:, 4])
            self.assertTrue((current[:, :3] > 0.).all())

    def test_announcement_state_and_handoff_are_not_interchangeable(self):
        D, S, A, A0 = arms(2)
        for args in ((*D, None, S[5], S[6]), (*S, A0[7], A0[8]), (*A, A0[7]),
                     (*A, D[1][2:], D[2][2:]), (*A, A0[7], A0[8][:-1])):
            with self.assertRaises(ValueError):
                titles.rows(*args)
        for arm, seq, layer, column in ((0, 1, 1, 17), (1, 5, 1, 27), (2, 5, 2, 19),
                                        (2, 5, 3, 27), (3, 7, 0, 12), (3, 7, 1, 18)):
            args = arms(2)[arm]
            args[seq][layer][0, column] += .05
            with self.subTest(arm=arm, layer=layer), self.assertRaises(ValueError):
                titles.rows(*args)

    def test_bad_title_or_receipt_cannot_cancel_between_siblings(self):
        for key in ('client', 'held', 'held_old', 'earmarked', 'due', 'plant_stock',
                    'batch_new', 'picked', 'gate_out', 'defer', 'backlog', 'q_salt'):
            A = arms(2)[2]
            problem = A[4]
            original = problem.allocation
            def corrupt(s, u):
                z = original(s, u)
                if u.shape[1] == 33:
                    z[key] = z[key].copy()
                    z[key][:2] += [.04, -.04]
                return z
            problem.allocation = corrupt
            with self.subTest(field=key), self.assertRaises(ValueError):
                titles.rows(*A)

    def test_announced_projection_and_surprise_quantity_are_different(self):
        _, S, A, _ = arms(1)
        self.assertLess(A[6][1][:, 32].min(), 0.)
        self.assertGreater(A[6][1][:, 32].max()*A[0].m.qref, .5625*A[5][1][:, 5].max())
        titles.rows(*A)
        # Above-cap xi is harmless for A. S stores a physical choice divided by qref.
        S[6][0][:, 32] = 2.
        with self.assertRaises(ValueError):
            titles.rows(*S)

    def test_manufacturing_and_gate_measures_cannot_be_substituted(self):
        S = arms(1)[1]
        def extended(s, u):
            z = allocate(s, u)
            z['physical'] = z['plant_stock']-z['held']
            z['physical_delivery'] = z['ds']+z['due']+z['backlog']-z['defer']
            return z
        S[4].allocation = extended
        titles.rows(*S)
        for k, other in (('physical', 'plant_stock'), ('physical_delivery', 'gate_out')):
            def confused(s, u):
                z = extended(s, u)
                z[k] = z[other]
                return z
            S[4].allocation = confused
            with self.subTest(measure=k), self.assertRaises(ValueError):
                titles.rows(*S)
