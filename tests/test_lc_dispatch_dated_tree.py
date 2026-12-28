from contextlib import contextmanager, nullcontext, redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_dated_tree as dated


class Toy(dated.live_tree.Tree):
    ns, nu, id, lam, adjust = 2, 13, 1, 1., 3.
    measure = dated.live_continuation.Continuation.measure

    def __init__(self, strict=True, nonlinear=False):
        self.m = SimpleNamespace(c0=SimpleNamespace(wage=2., output=3.))
        self.strict, self.nonlinear = strict, nonlinear
        self.center = np.array([.7, 0.])
        self.trace = ['original trace']
        self.seen = set()
        self.fail_child = None

    def phase(self, x):
        layer = int(x[0, 1].real)
        if self.strict and self.m.date[0] != layer:
            raise AssertionError('Allocation used another date')
        return layer

    def allocation(self, x, v):
        layer = self.phase(x)
        if layer == self.fail_child and np.iscomplexobj(v) and len(x) == 8**layer*(self.ns+self.nu+1):
            raise ValueError('Synthetic child allocation failure')
        factor = self.m.date[1] if self.strict else 1.
        return dict(u=v, flow=factor*v[:, 0], layer=layer, factor=factor)

    def move(self, x, z):
        self.phase(x)
        y = np.repeat(x[:, None], 8, axis=1)
        y[:, :, 0] = .5*x[:, :1] + z['flow'][:, None] + .125*np.arange(8)
        y[:, :, 1] += 1.
        return y

    def equations(self, x, z, future, scaled):
        layer = self.phase(x)
        if z['layer'] != layer or future['layer'] != layer+1:
            raise AssertionError('Child controls were evaluated under the parent date')
        self.seen.add((layer, z['factor'], future['factor']))
        out = z['u'].copy()
        out[:, 0] += .2*future['flow'].reshape(-1, 8).mean(axis=1) - .3*x[:, 0] - 1.
        out[:, 11] *= 2. if scaled else .5
        return out

    def residual(self, x, v, child=None, scaled=True):
        if self.phase(x) != 4 or (self.strict and self.m.date[1] != 1.):
            raise AssertionError('Terminal equation changed')
        out = v.copy()
        out[:, 0] = v[:, 0]**2 - 2. if self.nonlinear else v[:, 0] - 1. - .1*x[:, 0]
        return out


@contextmanager
def install(t, layer, j):
    if hasattr(t.m, 'date'):
        raise AssertionError('Date contexts must not nest')
    t.m.date = (layer, 1.25 if layer == j else 1.)
    try:
        yield t
    finally:
        del t.m.date


def seed(t):
    return [np.full((8**j, t.nu), .1) for j in range(5)]


class DatedTreeTests(unittest.TestCase):
    def test_both_target_layers_use_child_own_date_and_fixed_opening(self):
        for j in (1, 2):
            with self.subTest(j=j):
                t = Toy()
                v = seed(t)
                opening = t.center.copy()
                before = vars(t.m).copy()
                original = t.allocation, t.move, t.equations, t.residual
                solve = dated.Dated(t, j, install)
                with redirect_stdout(StringIO()):
                    x, u, trace = solve.correct(opening, v)
                self.assertLessEqual(trace[-1]['limit'], dated.live_continuation.P['internal'])
                self.assertEqual(len(trace), 2)
                self.assertEqual(solve.measure(x, u), {k: q for k, q in trace[-1].items() if k != 'alpha'})

                # Solve the synthetic policy independently using its affine law.
                factor = np.ones(5)
                factor[j] = 1.25
                slope, level = [.0]*4 + [.1], [.0]*4 + [1.]
                for layer in range(3, -1, -1):
                    loads = .2*factor[layer+1]
                    denominator = 1. + loads*slope[layer+1]*factor[layer]
                    slope[layer] = (.3 - .5*loads*slope[layer+1]) / denominator
                    level[layer] = (1. - loads*(slope[layer+1]*.4375 + level[layer+1])) / denominator
                for layer in range(5):
                    np.testing.assert_allclose(u[layer][:, 0], slope[layer]*x[layer][:, 0]+level[layer],
                                               rtol=0., atol=1.e-13)
                    np.testing.assert_allclose(u[layer][:, 1:], 0., atol=1.e-13)
                self.assertEqual(t.seen, {(i, factor[i], factor[i+1]) for i in range(4)})
                np.testing.assert_array_equal(x[0], opening[None])
                self.assertEqual(t.trace, ['original trace'])
                self.assertEqual(vars(t.m), before)
                self.assertEqual((t.allocation, t.move, t.equations, t.residual), original)
                for layer in v:
                    np.testing.assert_array_equal(layer, .1)

    def test_identity_schedule_keeps_original_measure_and_backtracking(self):
        reference, t = [Toy(strict=False, nonlinear=True) for _ in range(2)]
        view = dated.Dated(t, 1, lambda _t, _layer, _j: nullcontext())
        with redirect_stdout(StringIO()):
            x, v = dated.live_continuation.Continuation.correct(reference, 4, seed(reference))
            xx, vv, trace = view.correct(t.center[None], seed(t))
        self.assertLess(trace[1]['alpha'], 1.)
        self.assertEqual(trace, reference.trace)
        for received, expected in zip(xx + vv, x + v, strict=True):
            np.testing.assert_array_equal(received, expected)

    def test_complex_child_failure_restores_context_and_seed(self):
        t = Toy()
        v = seed(t)
        t.fail_child = 2
        solve = dated.Dated(t, 2, install)
        with self.assertRaisesRegex(ValueError, 'Synthetic child allocation failure'):
            solve.correct(t.center, v)
        self.assertFalse(hasattr(t.m, 'date'))
        self.assertEqual(t.trace, ['original trace'])
        for layer in v:
            np.testing.assert_array_equal(layer, .1)
        with self.assertRaisesRegex(ValueError, 'Complete seed'):
            solve.correct(t.center, v[:-1])


if __name__ == '__main__':
    unittest.main()
