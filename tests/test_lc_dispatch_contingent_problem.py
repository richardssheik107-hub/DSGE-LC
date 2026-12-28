"""Verify the #689 plan menu with the public synthetic #607 factory."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_contingent_problem as contingent, dispatch_model
from tests.test_lc_dispatch_defer_problem import factory, original_four


def setup(t):
    t.ix = 1
    return original_four(t)


class ContingentTests(unittest.TestCase):
    def test_zero_menu_nests_original_books_and_transition(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = setup(t)
            for j, arm in product((1, 2), ('demand', 'material')):
                with self.subTest(j=j, arm=arm):
                    model = contingent.Contingent(t, x, v, j, arm)
                    X, V = model.init(4, model.seed)
                    root = x[0].copy()
                    root[:, 3] -= 2.*t.m.p.shock_scales[3]
                    np.testing.assert_array_equal(model.lower, root)
                    self.assertFalse(np.shares_memory(model.start, x[0]))
                    for layer, (state, control) in enumerate(zip(X, V, strict=True)):
                        np.testing.assert_array_equal(state, x[layer])
                        np.testing.assert_array_equal(control[:, :32], v[layer])
                        base = t.allocation(x[layer], v[layer])
                        found = model.allocation(state, control)
                        self.assertEqual(set(found)-set(base), {'menu'} if layer == j-1 else set())
                        for key in base:
                            np.testing.assert_array_equal(found[key], base[key])
                        if 'menu' in found:
                            np.testing.assert_array_equal(found['menu'], 0.)
                    self.assertEqual(len(model.measure(X, V)['raw']), 5)

    def test_signs_and_only_plan_state_move_at_the_posting_layer(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = setup(t)
            for j, arm in product((1, 2), ('demand', 'material')):
                model = contingent.Contingent(t, x, v, j, arm)
                model.seed[j-1][:, 32] = .015+.002*np.arange(8**(j-1))
                X, V = model.init(4, model.seed)
                z = model.allocation(X[j-1], V[j-1])
                y = t.move(X[j-1], t.allocation(X[j-1], V[j-1][:, :32]))
                stored = X[j].reshape(-1, 8, 27)
                direction = np.tile([-1., -1., -1., -1., 1., 1., 1., 1.] if arm == 'demand'
                                    else [-1., -1., 1., 1.], 1 if arm == 'demand' else 2)
                np.testing.assert_array_equal(stored[:, :, :17], y[:, :, :17])
                np.testing.assert_array_equal(stored[:, :, 18:], y[:, :, 18:])
                wanted = z['planned'][:, None]+t.m.qref*V[j-1][:, -1:]*direction
                np.testing.assert_array_equal(stored[:, :, 17], wanted)
                later = model.allocation(X[j], V[j])
                self.assertNotIn('menu', later)
                np.testing.assert_array_equal(X[j+1], t.move(X[j], later).reshape(-1, 27))

    def test_original_rows_and_independent_discounted_conditional_means(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = setup(t)
            for arm, chosen in (('demand', (0, 1, 2, 3)), ('material', (0, 1, 4, 5))):
                model = contingent.Contingent(t, x, v, 2, arm)
                model.seed[1][:, 32] = .02
                model.seed[2][:, 0] += np.linspace(-.035, .04, 64)
                model.seed[2][:, 8] += np.linspace(-.01, .05, 64)
                X, V = model.init(4, model.seed)
                z = model.allocation(X[1], V[1])
                f = model.allocation(X[2], V[2])
                base = {k: v for k, v in z.items() if k != 'menu'}
                twins = {k: np.repeat(v, 2, axis=0) for k, v in f.items()}
                selector = [i for i in range(32) if i != 18]
                for scaled in (False, True):
                    unit = t.m.qref if scaled else 1.
                    observed = model.equations(X[1], z, f, scaled)
                    self.assertEqual(observed.shape, (8, 33))
                    original = t.equations(X[1], base, f, scaled)
                    np.testing.assert_array_equal(observed[:, selector], original[:, selector])
                    np.testing.assert_allclose(model.equations(X[1], z, twins, scaled, full=True),
                                               observed, atol=1.e-14, rtol=0.)
                    for row in range(8):
                        for sign, col in ((-1, 18), (1, 32)):
                            planned = z['planned'][row]+sign*z['menu'][row]
                            children = [8*row+i for i in range(8) if (i in chosen) == (sign < 0)]
                            mean = sum(t.m.p.beta*(z['consumption'][row, 1]/f['consumption'][i, 1])
                                       **t.m.p.gamma[1]*(planned-f['q'][i]) for i in children)/4.
                            self.assertAlmostEqual(observed[row, col], mean/unit, places=14)
                predecessor = model.allocation(X[0], V[0])
                np.testing.assert_array_equal(model.equations(X[0], predecessor, z, False),
                                              t.equations(X[0], predecessor, base, False))

    def test_complex_menu_and_rejects_nonpositive_target_or_wrong_layer(self):
        t = factory()
        with dispatch_model.installed(t, 'both'):
            x, v = setup(t)
            model = contingent.Contingent(t, x, v, 1, 'demand')
            X, V = model.init(4, model.seed)
            h = 1.e-23
            root = V[0].astype(complex)
            root[0, 32] += h*1j
            z = model.allocation(X[0], root)
            chosen = model.move(X[0], z)
            signs = np.repeat([-1., 1.], 4)
            np.testing.assert_allclose(chosen[0, :, 17].imag/h, t.m.qref*signs, rtol=0., atol=1.e-14)
            f = model.allocation(X[1], V[1])
            r = model.equations(X[0], z, f, False)
            disc = t.m.p.beta*(z['consumption'][0, 1]/f['consumption'][:, 1])**t.m.p.gamma[1]
            np.testing.assert_allclose(r[0, [18, 32]].imag/h,
                                       t.m.qref*np.array([-disc[:4].mean(), disc[4:].mean()]), atol=1.e-14)
            bad = V[0].copy()
            bad[0, 32] = 2.*z['planned'][0].real/t.m.qref
            with self.assertRaisesRegex(ValueError, 'strictly positive'):
                model.init(4, [bad, *V[1:]])
            with self.assertRaisesRegex(ValueError, 'registered parent'):
                model.init(4, v)


if __name__ == '__main__':
    unittest.main()
