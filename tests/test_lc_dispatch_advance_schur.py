"""Independent affine-tree tests for the announced deferral Schur step."""
import unittest
from collections import Counter

import numpy as np

from scripts.lc_evidence import dispatch_advance_schur as advance, live_tree


class StandardBlock:
    ns, nu = 27, 32

    def __init__(self, problem):
        self.allocation = problem.allocation
        self.move = problem.move
        self.equations = problem.equations
        self.nodes = Counter()

    def residual(self, x, v):
        return self.equations(x, self.allocation(x, v), None, True)

    def block(self, x, v, child):
        self.nodes[child is None] += len(x)
        return live_tree.Tree.block(self, x, v, child)


class AffineTree:
    branch = np.arange(8)
    weight = (branch+1)/36

    def __init__(self, target):
        self.j = target
        self.inner = StandardBlock(self)

    def allocation(self, x, v):
        z = {'v': v}
        if v.shape[1] == 33:
            z['option'] = v[:, 32]
            z['mu'] = .4*v[:, 32] + .31*x[:, 0]
        return z

    def move(self, x, z):
        v = z['v']
        y = np.zeros((len(x), 8, 28 if 'option' in z else 27), dtype=x.dtype)
        y[:, :, 0] = .5*x[:, :1] + (.2+.03*self.branch)*v[:, :1] + .05*self.branch
        if x.shape[1] == 28:
            y[:, :, 0] += .4*x[:, 27:28]
        if 'option' in z:
            y[:, :, 27] = (1+.1*self.branch)*z['option'][:, None]
        return y

    def average(self, child):
        return child.reshape(-1, 8) @ self.weight

    def equations(self, x, z, future, scaled):
        v = z['v']
        r = v.copy()
        r[:, 0] -= .1+.25*x[:, 0]
        if x.shape[1] == 28:
            r[:, 0] += .4*x[:, 27]
        if future is not None:
            expectation = self.average(future['v'][:, 0])
            r[:, 0] += .2*expectation
            if 'mu' in future:
                r[:, 0] -= .3*self.average(future['mu'])
            if 'option' in z:
                r[:, 32] += .35*v[:, 0] + .2*expectation - .4*x[:, 0] - .17
        return r

    def initial(self):
        x, v = [np.full((1, 27), .41)], []
        for j in range(5):
            n = 8**j
            u = np.zeros((n, 33 if j == self.j else 32))
            u[:, 0] = -.2 + .07*j + .031*(np.arange(n) % 13)
            u[:, 7] = np.arange(n)*.001
            if j == self.j:
                u[:, 32] = .12 - .05*(np.arange(n) % 5)
            v.append(u)
            if j < 4:
                next_state = self.move(x[j], self.allocation(x[j], u))
                x.append(next_state.reshape(8*n, next_state.shape[-1]))
        return x, v

    def residuals(self, x, v):
        z = [self.allocation(a, b) for a, b in zip(x, v, strict=True)]
        return [self.equations(x[j], current, z[j+1] if j < 4 else None, True)
                for j, current in enumerate(z)]


class AdvanceSchurTests(unittest.TestCase):
    def test_affine_tree_linearization(self):
        for target in (1, 2):
            with self.subTest(target=target):
                problem = AffineTree(target)
                x, v = problem.initial()
                original_x = [state.copy() for state in x]
                original_v = [control.copy() for control in v]
                residual = problem.residuals(x, v)
                self.assertGreater(np.max(np.abs(residual[target-1])), .1)
                update = advance.eliminate(problem, x, v)
                self.assertEqual(problem.inner.nodes, {False: 512 if target == 1 else 1, True: 4096})
                self.assertEqual(update[target][1].shape, (8**target, 33, 27))
                self.assertEqual(update[target+1][1].shape, (8**(target+1), 32, 28))
                self.assertTrue((update[0][1] == 0).all())
                self.assertGreater(np.max(np.abs(update[target][1][:, 32, 0])), .1)
                self.assertGreater(np.max(np.abs(update[target+1][1][:, 0, 27])), .1)
                if target == 2:
                    self.assertGreater(np.max(np.abs(update[1][1][:, 0, 0])), .1)
                for alpha in (.375, 1.):
                    xx, vv = advance.trial(problem, x, v, update, alpha)
                    np.testing.assert_array_equal(xx[0], x[0])
                    for j in range(4):
                        successor = problem.move(xx[j], problem.allocation(xx[j], vv[j]))
                        np.testing.assert_array_equal(xx[j+1], successor.reshape(xx[j+1].shape))
                    for old, new in zip(residual, problem.residuals(xx, vv), strict=True):
                        np.testing.assert_allclose(new, (1-alpha)*old, rtol=0., atol=2.e-13)
                for before, after in zip(original_x+original_v, x+v, strict=True):
                    np.testing.assert_array_equal(after, before)

    def test_wrong_target_or_layer_layout(self):
        problem = AffineTree(1)
        x, v = problem.initial()
        for target in (0, 3, 1., True):
            case = AffineTree(target)
            with self.subTest(target=target), self.assertRaises(ValueError):
                advance.eliminate(case, x, v)
        with self.assertRaisesRegex(ValueError, 'four-step'):
            advance.eliminate(problem, x[:-1], v[:-1])
        with self.assertRaisesRegex(ValueError, 'layer 2'):
            advance.eliminate(problem, [*x[:2], x[2][:, :27], *x[3:]], v)

    def test_rejects_nonfinite_trial_and_mismatched_update(self):
        problem = AffineTree(2)
        x, v = problem.initial()
        update = [(np.zeros_like(u), np.zeros((*u.shape, a.shape[1])))
                  for a, u in zip(x, v, strict=True)]
        with self.assertRaisesRegex(ValueError, 'Finite step'):
            advance.trial(problem, x, v, update, np.inf)
        with self.assertRaisesRegex(ValueError, 'Finite step'):
            advance.trial(problem, x, v, update, '1')
        g, H = update[1]
        update[1] = g, H[:, :, :-1]
        with self.assertRaisesRegex(ValueError, 'layer 1'):
            advance.trial(problem, x, v, update, 1.)


if __name__ == '__main__':
    unittest.main()
