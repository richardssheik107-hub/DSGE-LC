import unittest

import numpy as np

from scripts.lc_evidence import dispatch_defer_schur as schur, live_tree


class Inner:
    ns, nu = 27, 32

    def __init__(self, problem):
        self.problem = problem
        self.blocks = []
        self.allocation = problem.allocation
        self.move = problem.move
        self.equations = problem.equations
        self.residual = problem.residual

    def block(self, x, v, child):
        if x.shape[1] != self.ns or v.shape[1] != self.nu:
            raise AssertionError('Original blocks may only handle original dimensions')
        self.blocks.append((len(x), child is None))
        return live_tree.Tree.block(self, x, v, child)


class LinearTree:
    def __init__(self):
        self.inner = Inner(self)

    def allocation(self, x, v):
        return dict(x=x, control=v)

    def move(self, x, z):
        v = z['control']
        root = v.shape[1] == 33
        branch = np.arange(8)
        y = np.zeros((len(x), 8, 28 if root else 27), dtype=x.dtype)
        y[:, :, 0] = .4*x[:, :1] + (.2+.03*branch)*v[:, :1] + .05*branch
        y[:, :, 1] = .25*x[:, 1, None] - .07*branch
        if root:
            y[:, :, 27] = v[:, 32, None]
        if x.shape[1] == 28:
            y[:, :, 0] += .25*x[:, 27, None]
        return y

    def equations(self, x, current, future, scaled):
        v = current['control']
        if future['control'].shape != (8*len(x), 32):
            raise AssertionError('Child controls must be flat and in original order')
        later = future['control'][:, 0].reshape(-1, 8)
        branch = np.arange(8)
        r = v.copy()
        r[:, 0] += (.2*later*(1.+.1*branch)).mean(1) - .4*x[:, 0] - .13
        if v.shape[1] == 33:
            r[:, 0] += .3*v[:, 32]
            backlog = future['x'][:, 27].reshape(-1, 8).mean(1)
            r[:, 32] += .45*v[:, 0] + (later*(-.05+.01*branch)).mean(1) + .2*backlog - .17
        if x.shape[1] == 28:
            r[:, 0] += .6*x[:, 27]
        return r

    def residual(self, x, v):
        r = v.copy()
        r[:, 0] -= .05+.5*x[:, 0]-.1*x[:, 1]
        return r


def states(problem, opening, v):
    x = [opening]
    for policy in v[:-1]:
        a = x[-1]
        children = problem.move(a, problem.allocation(a, policy))
        x.append(children.reshape(-1, children.shape[-1]))
    return x


def equations(problem, x, v):
    controls = [problem.allocation(a, b) for a, b in zip(x, v, strict=True)]
    return [problem.equations(x[j], a, b, True) for j, (a, b) in enumerate(zip(controls, controls[1:]))] + [
        problem.residual(x[-1], v[-1])]


def fixture(problem, roots, depth):
    opening = np.zeros((roots, 27))
    opening[:, 0] = np.linspace(.2, .6, roots)
    v = [np.full((roots*8**j, 33 if j == 0 else 32), .025) for j in range(depth+1)]
    for j, layer in enumerate(v):
        layer[:, 0] += np.arange(len(layer))/1000. + .03*j
    return states(problem, opening, v), v


class DeferSchurTests(unittest.TestCase):
    def test_matches_full_dense_newton_with_two_root_batches(self):
        problem = LinearTree()
        x, v = fixture(problem, 2, 2)
        positions = [(j, i, k) for j, layer in enumerate(v) for i in range(len(layer))
                     for k in ((0, 32) if j == 0 else (0,))]

        def take(a):
            return np.array([a[j][i, k] for j, i, k in positions])

        def evaluate(active):
            policy = [a.copy() for a in v]
            for q, (j, i, k) in zip(active, positions, strict=True):
                policy[j][i, k] = q
            return take(equations(problem, states(problem, x[0], policy), policy))

        current = take(v)
        r = evaluate(current)
        # In this affine toy, central unit differences recover the full dense
        # Jacobian with independent recomputation of states, without a Schur step.
        D = np.column_stack([(evaluate(current + e) - evaluate(current - e))*.5 for e in np.eye(len(r))])
        expected = np.linalg.solve(D, -r)
        update = schur.eliminate(problem, x, v)
        self.assertEqual(problem.inner.blocks, [(84, True), (44, True)])
        np.testing.assert_array_equal(update[0][1], np.zeros((2, 33, 27)))
        self.assertEqual(update[1][1].shape, (16, 32, 28))
        self.assertGreater(np.min(abs(update[1][1][:, 0, 27])), .1)
        for alpha in (.375, 1.):
            with self.subTest(alpha=alpha):
                a, b = schur.trial(problem, x, v, update, alpha)
                np.testing.assert_allclose(take(b), current + alpha*expected, atol=2.e-13, rtol=0.)
                np.testing.assert_array_equal(a[0], x[0])
                np.testing.assert_allclose(a[1][:, 27], np.repeat(b[0][:, 32], 8), atol=1.e-14, rtol=0.)
                for row in equations(problem, a, b):
                    self.assertLessEqual(float(abs(row).max()), (1.-alpha)*float(abs(r).max())+2.e-13)
        np.testing.assert_array_equal(take(v), current)

    def test_three_steps_preserve_original_dynamic_and_terminal_blocks(self):
        problem = LinearTree()
        x, v = fixture(problem, 1, 3)
        update = schur.eliminate(problem, x, v)
        self.assertEqual(sum(n for n, leaf in problem.inner.blocks if leaf), 512)
        self.assertEqual(sum(n for n, leaf in problem.inner.blocks if not leaf), 64)
        a, b = schur.trial(problem, x, v, update, 1.)
        self.assertEqual([item.shape for item in a], [(1, 27), (8, 28), (64, 27), (512, 27)])
        for row in equations(problem, a, b):
            self.assertLess(float(abs(row).max()), 2.e-13)

    def test_rejects_a_missing_backlog_or_bad_update(self):
        problem = LinearTree()
        x, v = fixture(problem, 1, 2)
        with self.assertRaisesRegex(ValueError, 'Complete finite deferral'):
            schur.eliminate(problem, [x[0], x[1][:, :27], x[2]], v)
        with self.assertRaisesRegex(ValueError, 'Two- or three-step'):
            schur.eliminate(problem, x[:-1], v[:-1])
        update = schur.eliminate(problem, x, v)
        g, H = update[1]
        update[1] = g, H[:, :, :-1]
        with self.assertRaisesRegex(ValueError, 'Complete finite Schur update'):
            schur.trial(problem, x, v, update, .5)
