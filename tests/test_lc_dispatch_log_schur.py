from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_log_schur as schur


class Toy(schur.live_tree.Tree):
    ns, nu = 27, 32

    def __init__(self):
        self.prob = np.arange(1., 9.) / 36.
        self.m = SimpleNamespace(p=SimpleNamespace(beta=.91, gamma=[1., 1., 1., 1.7]))

    def allocation(self, x, v):
        c = np.ones((len(x), 4), dtype=np.result_type(x, v))
        c[:, 3] = np.exp(v[:, 10] + .13 * x[:, 0])
        return dict(consumption=c, bond_price=np.exp(v[:, 9] + .2 * x[:, 0]), control=v)

    def move(self, x, z):
        child = np.repeat(x[:, None], 8, axis=1)
        child[:, :, 0] = .6 * x[:, 0, None] + .4 * z['control'][:, 9, None] + .015 * np.arange(8)
        return child

    def equations(self, x, z, future, scaled):
        now, later = z['consumption'][:, 3], future['consumption'][:, 3].reshape(len(x), 8)
        beta, gamma = self.m.p.beta, self.m.p.gamma[3]
        df = beta * (((now[:, None] / later)**gamma) @ self.prob)
        out = z['control'].copy()
        out[:, 9] = (z['bond_price'] - df) / (beta if scaled else 1.)
        return out

    def residual(self, x, v, child=None, scaled=True):
        out = v.copy()
        out[:, 9] = 2. * v[:, 9] + x[:, 0]
        out[:, 10] = v[:, 10] + .06 * x[:, 0]
        return out


class LogSchurTests(unittest.TestCase):
    def test_only_dynamic_financier_row_changes_and_leaf_uses_original_block(self):
        tree = Toy()
        view = schur.SchurView(tree)
        x = [np.zeros((8**j, 27)) for j in (0, 1)]
        v = [np.full((8**j, 32), .1) for j in (0, 1)]
        z, future = [tree.allocation(a, b) for a, b in zip(x, v, strict=True)]
        before = tree.equations(x[0], z, future, True)
        after = view.equations(x[0], z, future, True)
        np.testing.assert_array_equal(np.delete(after, 9, axis=1), np.delete(before, 9, axis=1))
        self.assertNotEqual(before[0, 9], after[0, 9])
        dictionaries = vars(tree).copy()
        original = [tree.equations, tree.residual, tree.block, tree.eliminate, tree.trial]
        step = view.eliminate(x, v)
        reference = tree.eliminate(x, v)
        for a, b in zip(step[-1], reference[-1], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(tree.equations(x[0], z, future, True), before)
        self.assertEqual(vars(tree), dictionaries)
        self.assertEqual([tree.equations, tree.residual, tree.block, tree.eliminate, tree.trial], original)

    def test_complex_step_contains_the_child_affine_term_and_state_direction(self):
        tree = Toy()
        x = np.zeros((1, 27))
        v = np.zeros((1, 32))
        x[0, 0] = .15
        v[0, 9:11] = [.11, .20]
        cv = np.zeros((1, 8, 32))
        g = np.zeros_like(cv)
        h = np.zeros((1, 8, 32, 27))
        cv[0, :, 10] = np.linspace(.05, .19, 8)
        g[0, :, 10] = np.linspace(.2, .41, 8)
        h[0, :, 10, 0] = np.linspace(.08, .24, 8)
        delta, response = schur.SchurView(tree).block(x, v, (cv, g, h))

        gamma, beta = tree.m.p.gamma[3], tree.m.p.beta
        y = .6 * x[0, 0] + .4 * v[0, 9] + .015 * np.arange(8)
        f = cv[0, :, 10] + .13 * y
        p = tree.prob * np.exp(-gamma * f)
        current = v[0, 10] + .13 * x[0, 0]
        row = v[0, 9] + .2 * x[0, 0] - np.log(beta) - gamma * current - np.log(p.sum())
        p /= p.sum()
        loading = p @ (h[0, :, 10, 0] + .13)
        d_control = 1. + .4 * gamma * loading
        d_state = .2 - .13 * gamma + .6 * gamma * loading
        child_affine = gamma * (p @ g[0, :, 10])
        self.assertAlmostEqual(delta[0, 9], (-row - child_affine - gamma * v[0, 10]) / d_control, places=13)
        self.assertAlmostEqual(response[0, 9, 0], -d_state / d_control, places=13)
        np.testing.assert_array_equal(response[0, 9, 1:], 0.)
        self.assertAlmostEqual(delta[0, 10], -v[0, 10], places=13)
        no_affine, _ = schur.SchurView(tree).block(x, v, (cv, np.zeros_like(g), h))
        self.assertAlmostEqual(delta[0, 9] - no_affine[0, 9], -child_affine / d_control, places=13)

    def test_logsumexp_preserves_the_imaginary_part_when_direct_mass_overflows(self):
        h = 1.e-25
        q = np.array([.7 * (1. + h * 1j)])
        c = np.array([1.e200 * (1. + 2. * h * 1j)])
        later = np.full((1, 8), 1.e-200 * (1. - 3. * h * 1j))
        result, = schur._log_euler(q, c, later, np.full(8, 1. / 8), .91, 2.)
        self.assertAlmostEqual(result.real, np.log(.7) - np.log(.91) - 2. * (np.log(1.e200) - np.log(1.e-200)))
        self.assertAlmostEqual(result.imag / h, 1. - 2. * (2. + 3.), places=13)

    def test_nonpositive_financier_levels_and_invalid_weights_are_rejected(self):
        q = np.array([.7])
        c, f = np.ones(1), np.ones((1, 8))
        for inputs in ((q * 0., c, f), (q, -c, f), (q, c, f * 0.), (q, c + np.nan, f)):
            with self.assertRaisesRegex(ValueError, 'Positive finite'):
                schur._log_euler(*inputs, np.full(8, 1. / 8), .91, 2.)
        tree = Toy()
        tree.prob[0] = 0.
        with self.assertRaisesRegex(ValueError, 'probability'):
            schur.SchurView(tree)
