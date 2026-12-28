"""Synthetic checks of zero-exercise descendants on both registered clocks."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_intent_null as audit


def sample(j):
    m = SimpleNamespace(qref=2., late=.25, e=.25)
    t = SimpleNamespace(m=m, prob=np.full(8, .125))
    x = [np.zeros((8**i, 27)) for i in range(5)]
    v = [np.zeros((8**i, 32)) for i in range(5)]
    for s in x:
        s[:, 5] = 2.
    X, V = [a.copy() for a in x], [a.copy() for a in v]
    X[j][:, 17] = .7
    V[j][:, 3] = .8
    U, W = [a.copy() for a in x[j:]], [a.copy() for a in v[j:]]
    Z, Y = [a.copy() for a in X[j:]], [a.copy() for a in V[j:]]
    def allocation(s, u):
        return {'defer':m.qref*np.clip(u[:, 32], 0., .5625*s[:, 5]/m.qref)}
    prob = SimpleNamespace(m=m, inner=t, j=j, start=x[0].copy(), allocation=allocation)
    n = 8**j
    V[j] = np.column_stack((V[j], np.full(n, -.75)))
    W[0] = np.column_stack((W[0], np.zeros(n)))
    X[j+1] = np.column_stack((X[j+1], np.zeros(n*8)))
    U[1] = np.column_stack((U[1], np.zeros(n*8)))
    return t, x, v, j, prob, X, V, U, W, Z, Y


class NullContinuations(unittest.TestCase):
    def test_negative_xi_is_exact_zero_and_parents_differ_across_pairs(self):
        for j in (1, 2):
            result = audit.check(*sample(j))
            expected = dict(total=8**j, exact=8**j, tiny=0, other=0,
                            state=0., control=0., tiny_state=0., tiny_control=0.)
            self.assertEqual(result, dict(S_minus_D=expected, A_minus_A0=expected))

    def test_individual_descendants_and_control_only_at_target(self):
        for j in (1, 2):
            args = sample(j)
            _, _, _, _, p, X, V, U, W, Z, Y = args
            W[0][:3, 32] = [-5.e-9, 5.e-9, np.nextafter(5.e-9, 1.)]
            V[j][:3, 32] = [2., 5.e-9, 1.e-14]
            U[1][:, 27] = np.repeat(W[0][:, 32]*2., 8)
            X[j+1][:, 27] = np.repeat(p.allocation(X[j], V[j])['defer'], 8)
            leaves = 8**(4-j)
            # A real exercise just outside the tiny group cannot contaminate it.
            W[-1][3*leaves-1, 31] = 100.
            U[-1][2*leaves-1, 26] = -.013
            W[0][0, 3] = .031
            U[1][3*8, 1] = -.19
            W[-1][-1, 31] = 3.e-14
            Y[-1][leaves-1, 31] = -200.
            Z[1][8, 4] = .4
            V[-1][3*leaves-1, 31] = -.08
            X[-1][3*leaves, 26] = .01
            Y[0][-1, 31] = -.003
            result = audit.check(*args)
            counts = dict(total=8**j, exact=8**j-3, tiny=2, other=1)
            self.assertEqual(result['S_minus_D'], dict(**counts, state=.19, control=3.e-14,
                                                       tiny_state=.013, tiny_control=.031))
            self.assertEqual(result['A_minus_A0'], dict(**counts, state=.01, control=.003,
                                                        tiny_state=.4, tiny_control=.08))

    def test_empty_zero_group_is_not_counted_as_evidence(self):
        args = sample(1)
        args[8][0][:, 32] = .1
        args[7][1][:, 27] = .2
        args[8][-1][:, 4] = 3.
        self.assertEqual(audit.check(*args)['S_minus_D'],
                         dict(total=8, exact=0, tiny=0, other=8, state=0., control=0.,
                              tiny_state=0., tiny_control=0.))

    def test_no_spliced_states_missing_children_or_unmatched_repayment(self):
        for array, depth, col in ((7, 0, 26), (9, 0, 2), (7, 1, 27), (5, 3, 27)):
            args = sample(2)
            args[array][depth][0, col] += .01
            with self.assertRaises(ValueError):
                audit.check(*args)
        args = sample(1)
        args[10][-1] = args[10][-1][:-1]
        with self.assertRaises(ValueError):
            audit.check(*args)
