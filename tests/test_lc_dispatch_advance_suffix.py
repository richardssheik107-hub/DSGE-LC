"""Synthetic bridge checks for the #664 physical suffix audit."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_advance_suffix as suffix


def fixture(j=1):
    m = SimpleNamespace(e=.25, late=.25, qref=2., pref=4.,
                        successors=lambda x, z: np.repeat(x[:, None, :], 16, axis=1))
    t = SimpleNamespace(m=m)
    x = [np.zeros((8 ** i, 27 + int(i == j + 1))) for i in range(5)]
    v = [np.zeros((8 ** i, 32 + int(i == j))) for i in range(5)]
    for layer in x:
        layer[:, 5] = 4.
    xi = np.resize([-.25, .5, 1.375], 8 ** j)
    v[j][:, 32] = xi
    x[j][:, 0] = np.resize([1., 0., -1.], 8 ** j)
    x[j + 1][:, -1] = np.repeat(np.resize([0., 1., 2.25], 8 ** j), 8)

    def announced(state, controls):
        if controls.shape[1] == 32:
            return physical(None, state, controls)
        xi = controls[:, 32]
        u = np.where(xi < 0., 0., np.where(xi > 1.125, 1.125, xi))
        z = physical(None, state, np.column_stack((controls[:, :32], u)))
        z.update(xi=xi, mu_upper=4. * np.maximum(xi - 1.125, 0.),
                 mu_lower=4. * np.maximum(-xi, 0.))
        return z

    def equations(state, z, f, scaled, full=False):
        r = np.zeros((len(state), 33))
        r[:, 32] = (state[:, 0] + z['mu_upper'] - z['mu_lower']) / (m.pref if scaled else 1.)
        return r

    problem = SimpleNamespace(j=j, inner=t, allocation=announced, equations=equations)
    low = x[j].copy()
    low[:, 3] -= .25
    return problem, x, v, low


def physical(_, state, controls):
    n = len(state)
    z = dict(q=np.full(n, 2.), defer=np.zeros(n), backlog=np.zeros(n))
    if controls.shape[1] == 33:
        z.update(defer=2. * controls[:, 32], option=np.ones(n))
    if state.shape[1] == 28:
        z['backlog'] = state[:, 27]
    return z


class AdvanceSuffixTests(TestCase):
    def run_bridge(self, *fixture_args):
        self.visits = []
        with (patch.object(suffix.prior.Forest, 'allocation', new=physical),
              patch.object(suffix.prior.Forest, 'equations', new=self.old_equations),
              patch.object(suffix.edges, 'audit', side_effect=self.edges),
              patch.object(suffix.faces, 'audit', side_effect=self.faces),
              patch.object(suffix.derivative, 'audit', side_effect=self.derivative)):
            return suffix.audit(*fixture_args)

    @staticmethod
    def old_equations(_forest, x, z, f, scaled, full=False):
        return np.column_stack((np.zeros((len(x), 32)), x[:, 0]))

    def edges(self, forest, X, V):
        self.assertIsInstance(forest, suffix.prior.Forest)
        roots = len(X[0])
        leaves = len(X[-1])
        parents = (leaves - roots) // 7
        np.testing.assert_allclose(V[0][:, 32], np.resize([0., .5, 1.125], roots))
        np.testing.assert_allclose(X[1][:, 27], np.repeat(2. * V[0][:, 32], 8))
        forest.allocation(X[1], V[1])
        return {'initial': 0.}, {'stock': .5}, dict(
            roots=roots, leaves=leaves, parents=parents, signed_parents=2 * parents,
            depth=len(X) - 1, edges=32 * parents)

    @staticmethod
    def faces(forest, X, V):
        roots = len(X[0])
        leaves = len(X[-1])
        parents = (leaves - roots) // 7
        forest.allocation(X[-1], V[-1])
        return {'leaf': 0.}, {'stock': .25}, dict(
            roots=roots, terminal_nodes=4 * leaves, nodes=4 * (parents + leaves) - 2 * roots)

    def derivative(self, t, x, z, f):
        n = len(x)
        self.visits.append((float(x[0, 3]), len(f['backlog'])))
        np.testing.assert_allclose(f['backlog'], np.repeat(z['defer'], 16))
        np.testing.assert_array_equal(f['defer'], np.zeros(n * 16))
        return x[:, 0], {'defer_partial': 0.}

    def test_reopens_both_ends_and_one_full_kernel_per_target_at_each_clock(self):
        for j in (1, 2):
            with self.subTest(j=j):
                args = fixture(j)
                n = 8 ** j
                maxima, minima, counts, choice = self.run_bridge(*args)
                self.assertTrue(all(v == 0. for v in maxima.values()), maxima)
                self.assertEqual(minima, {'stock': .25})
                self.assertEqual(counts['option_edges'], 32 * n)
                self.assertEqual(counts['option_endpoints'], 2 * n)
                self.assertEqual(counts['terminal_nodes'], 4 * 8 ** 4)
                self.assertEqual(sum(choice.values()), n)
                self.assertEqual(choice['lower'], len(range(0, n, 3)))
                self.assertEqual(self.visits, [(-.25, 16 * n), (0., 16 * n)])

    def test_flags_bad_prices_and_post_target_allocation_separately(self):
        p, x, v, low = fixture()
        good = p.allocation

        def wrong(state, controls):
            allocation = good(state, controls)
            if controls.shape[1] == 33:
                allocation['mu_upper'] += .25
            if state.shape[1] == 28:
                allocation['q'] += .5
            return allocation

        p.allocation = wrong
        maxima, _, _, _ = self.run_bridge(p, x, v, low)
        self.assertAlmostEqual(maxima['advance_multiplier'], .25)
        self.assertAlmostEqual(maxima['advance_stationarity'], .25)
        self.assertAlmostEqual(maxima['advance_option_row_raw'], .25)
        self.assertAlmostEqual(maxima['advance_allocation'], .5)

    def test_rejects_incomplete_tree_and_inherited_face(self):
        p, x, v, low = fixture()
        with self.assertRaisesRegex(ValueError, 'Complete four-step'):
            suffix.audit(p, x[:-1], v, low)
        with self.assertRaisesRegex(ValueError, 'Complete finite'):
            suffix.audit(p, x, v, low[:-1])
