"""#667. Four synthetic policy paths at the same target addresses."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_revoke_joint as joint
from tests.test_lc_dispatch_advance_ledger import allocation, successors
from tests.test_lc_dispatch_revoke_compare import revoked


def states(start, controls):
    """Propagate the synthetic 0.99-survival accounts, including the one-time carry."""
    x = [start.copy()]
    for v in controls[:-1]:
        z = allocation(x[-1], v)
        y = successors(x[-1], z)[:, 1::2].reshape(-1, 27)
        if v.shape[1] == 33:
            y = np.column_stack((y, np.repeat(z['defer'], 8)))
        x.append(y)
    return x


def contrasts(j):
    problem, x, v, _, V, _, W = revoked(j)
    problem.m.loss = .99
    problem.inner.allocation = problem.allocation = allocation
    x, X = states(x[0], v), states(x[0], V)
    Z = states(X[j], W)
    d, _, a = joint.advance.compare.paths(problem, x, v, X, V)
    d0, _, a0 = joint.compare.paths(problem, x, v, X, V, Z, W)
    np.testing.assert_array_equal(d, d0)
    # The unannounced right S has D's parent, whereas A0 inherits A's.
    surprise = SimpleNamespace(inner=problem.inner, m=problem.m, start=x[j], allocation=allocation)
    U = [u.copy() for u in v[j:]]
    U[0][:, 0] += .1
    U[0] = np.column_stack((U[0], np.full(8**j, .125)))
    ds, _, s = joint.advance.joint.compare.paths(surprise, x, v, j, states(x[j], U), U)
    np.testing.assert_array_equal(d, ds)
    return a, a0, s


def panels():
    # Repeat synthetic opening pairs in a full calendar with one delayed target.
    short, long = contrasts(1), contrasts(2)
    a, a0 = ({k: [] for k in ('response', *joint.advance.EXTRA)} for _ in range(2))
    s = []
    for i in range(22):
        announced, withdrawn, surprise = long if i == 7 else short
        for dest, table in ((a, announced), (a0, withdrawn)):
            dest['response'].append(np.tile(np.column_stack([table[k] for k in joint.KEYS]), (8, 1)))
            for k in joint.advance.EXTRA:
                dest[k].append(np.tile(table[k], 8))
        s.append(np.tile(np.column_stack([surprise[k] for k in joint.advance.joint.KEYS]), (8, 1)))
    return a, a0, joint.advance.surprise(dict(change=s))


class RevokeJoint(unittest.TestCase):
    def setUp(self):
        self.a, self.a0, self.s = panels()

    def test_four_environments_on_original_units_and_own_market_denominators(self):
        a, b, s = self.a, self.a0, self.s
        direct = joint.paired(a, b)
        self.assertEqual(sum(map(len, direct)), 1856)
        self.assertTrue(np.any(a['new_scale'][7] != 1.))
        self.assertTrue(np.any(a['new_ratio'][7] != b['new_ratio'][7]))
        interaction = joint.advance.difference(direct, s)
        self.assertGreater(np.max(abs(interaction[7])), 0.)
        for i, effect in enumerate(direct):
            np.testing.assert_allclose(a['response'][i], b['response'][i]+effect, atol=1.e-13)
            np.testing.assert_allclose(a['response'][i]-s[i], b['response'][i]+interaction[i], atol=1.e-13)
            np.testing.assert_allclose(effect[:, joint.KEYS.index('stock_change')],
                                       (a['new_ratio'][i]-b['new_ratio'][i])*a['new_scale'][i],
                                       rtol=0., atol=1.e-13)
            self.assertGreater(np.max(abs(effect[:, joint.KEYS.index('c')])), 0.)
            np.testing.assert_allclose(effect[:, joint.KEYS.index('next_picked')],
                                       effect[:, joint.KEYS.index('defer')]+.65625*effect[:, joint.KEYS.index('c')],
                                       rtol=0., atol=1.e-13)
        impact = joint.advance.impact
        joint.advance.reconcile(impact(a['response']), impact(direct), impact(b['response']))
        joint.advance.reconcile(impact(joint.advance.difference(a['response'], s)),
                                impact(interaction), impact(b['response']))

    def test_rejects_nonshared_original_or_announced_bases(self):
        for name in ('old_ratio', 'old_base', 'new_base', 'new_scale'):
            with self.subTest(name=name), self.assertRaises((AssertionError, ValueError)):
                b = dict(self.a0)
                b[name] = list(b[name])
                b[name][7] = b[name][7].copy()
                b[name][7][:2] += [.01, -.01]
                joint.paired(self.a, b)

    def test_offsetting_address_errors_cannot_hide_a_different_prefix_or_delivery(self):
        for name in (*joint.compare.PREV, 'defer', 'picked', 'next_picked', 'next_backlog',
                     'c', 'gate', 'stock', 'q'):
            with self.subTest(name=name), self.assertRaises((AssertionError, ValueError)):
                b = dict(self.a0, response=list(self.a0['response']))
                b['response'][7] = b['response'][7].copy()
                b['response'][7][-2:, joint.KEYS.index(name)] += [.01, -.01]
                joint.paired(self.a, b)

    def test_even_common_exercise_in_both_arms_violates_withdrawal(self):
        # A common error cancels from every A minus A0 equation.
        for panel in (self.a, self.a0):
            panel['response'][0][0, joint.KEYS.index('defer')] += .01
        with self.assertRaises((AssertionError, ValueError)):
            joint.paired(self.a, self.a0)

    def test_incomplete_calendar_or_wrong_number_of_branches(self):
        for changes in (self.a0['response'][:-1], [*self.a0['response'][:-1], self.a0['response'][-1][:-1]]):
            with self.assertRaises(ValueError):
                joint.paired(self.a, dict(self.a0, response=changes))


if __name__ == '__main__':
    unittest.main()
