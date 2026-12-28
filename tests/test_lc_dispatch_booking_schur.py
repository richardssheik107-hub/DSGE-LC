"""Synthetic tests for the booking parent's control and delivery's state."""
from collections import Counter
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_booking_schur as booking, live_tree


class OriginalSuffix:
    ns, nu = 27, 32

    def __init__(self, problem):
        self.allocation = problem.allocation
        self.move = problem.move
        self.equations = problem.equations
        self.nodes = Counter()

    def residual(self, x, v):
        return self.equations(x, self.allocation(x, v), None, True)

    def block(self, x, v, child):
        if x.shape[1] != self.ns or v.shape[1] != self.nu:
            raise AssertionError('Booking reached the original-width suffix')
        self.nodes[child is None] += len(x)
        return live_tree.Tree.block(self, x, v, child)


class AffineBooking:
    branches = np.arange(8)

    def __init__(self, target, weight=None):
        self.j = target
        self.weight = (self.branches+1)/36 if weight is None else weight
        self.inner = OriginalSuffix(self)

    def allocation(self, x, v):
        z = {'v': v, 'flow': v[:, 0]+.4*x[:, 0]}
        if v.shape[1] == 33:
            z['booking'] = v[:, 32] - .15*x[:, 0]
        if x.shape[1] == 28:
            z['received'] = x[:, 27] + .2*v[:, 0]
        return z

    def move(self, x, z):
        y = np.zeros((len(x), 8, 28 if 'booking' in z else 27), dtype=x.dtype)
        y[:, :, 0] = .55*x[:, :1] + (.11+.04*self.branches)*z['flow'][:, None] + .08*self.branches
        if 'booking' in z:
            y[:, :, 27] = (.3+.05*self.branches)*z['booking'][:, None]
        if 'received' in z:
            y[:, :, 0] += .31*z['received'][:, None]
        return y

    def average(self, array):
        return array.reshape(-1, 8) @ self.weight

    def equations(self, x, z, children, scaled):
        if not scaled:
            raise AssertionError('The Schur block must use scaled equations')
        r = z['v'].copy()
        r[:, 0] -= .1+.21*x[:, 0]
        if 'received' in z:
            r[:, 0] += .37*z['received']
        if children is not None:
            avg_flow = self.average(children['flow'])
            r[:, 0] += .22*avg_flow
            if 'booking' in children:
                r[:, 0] += .18*self.average(children['booking'])
            if 'booking' in z:
                avg_received = self.average(children['received'])
                r[:, 32] += .28*r[:, 0] - .4*x[:, 0] + .2*avg_received - .13
        return r

    def state(self, root, v):
        x = [root]
        for u in v[:-1]:
            y = self.move(x[-1], self.allocation(x[-1], u))
            x.append(y.reshape(-1, y.shape[2]))
        return x

    def initial(self):
        v = []
        for i in range(5):
            n = 8**i
            u = np.zeros((n, 32+int(i == self.j-1)))
            u[:, 0] = -.25+.06*i+.031*(np.arange(n) % 11)
            u[:, 7] = np.arange(n)*.001
            if i == self.j-1:
                u[:, 32] = .09-.031*(np.arange(n) % 3)
            v.append(u)
        return self.state(np.full((1, 27), .42), v), v

    def residuals(self, x, v):
        z = [self.allocation(a, b) for a, b in zip(x, v, strict=True)]
        return [self.equations(a, current, z[i+1] if i < 4 else None, True)
                for i, (a, current) in enumerate(zip(x, z, strict=True))]


class BookingSchurTests(TestCase):
    def test_full_affine_trees(self):
        for j in (1, 2):
            with self.subTest(target=j):
                problem = AffineBooking(j)
                x, v = problem.initial()
                original = [a.copy() for a in x+v]
                old = problem.residuals(x, v)
                update = booking.eliminate(problem, x, v)
                self.assertEqual(problem.inner.nodes, {False: 512+(64 if j == 1 else 0), True: 4096})
                self.assertEqual(update[j-1][1].shape, (8**(j-1), 33, 27))
                self.assertEqual(update[j][1].shape, (8**j, 32, 28))
                np.testing.assert_array_equal(update[0][1], 0.)
                self.assertGreater(np.max(np.abs(update[j][1][:, 0, 27])), .2)
                for alpha in (.375, 1.):
                    xx, vv = booking.trial(problem, x, v, update, alpha)
                    for actual, expected in zip(xx, problem.state(x[0], vv), strict=True):
                        np.testing.assert_array_equal(actual, expected)
                    for before, after in zip(old, problem.residuals(xx, vv), strict=True):
                        np.testing.assert_allclose(after, (1.-alpha)*before, atol=2e-13, rtol=0.)
                for before, after in zip(original, x+v, strict=True):
                    np.testing.assert_array_equal(before, after)

    def test_dense_newton_along_a_selected_path(self):
        branch = 6
        weight = np.eye(8)[branch]
        for j in (1, 2):
            with self.subTest(target=j):
                problem = AffineBooking(j, weight)
                x, v = problem.initial()
                nodes = [0]
                for _ in range(4):
                    nodes.append(8*nodes[-1]+branch)
                slots = [(i, node, 0) for i, node in enumerate(nodes)] + [(j-1, nodes[j-1], 32)]

                def path_rows(controls):
                    r = problem.residuals(problem.state(x[0], controls), controls)
                    return np.array([r[i][n, k] for i, n, k in slots])

                jacobian = []
                eps = 1e-3
                for i, node, k in slots:
                    up, down = [a.copy() for a in v], [a.copy() for a in v]
                    up[i][node, k] += eps
                    down[i][node, k] -= eps
                    jacobian.append((path_rows(up)-path_rows(down))/(2.*eps))
                expected = np.linalg.solve(np.column_stack(jacobian), -path_rows(v))
                update = booking.eliminate(problem, x, v)
                _, trial_v = booking.trial(problem, x, v, update, 1.)
                actual = np.array([trial_v[i][n, k]-v[i][n, k] for i, n, k in slots])
                np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0.)

    def test_rejects_the_wrong_booking_layer_or_update_width(self):
        problem = AffineBooking(2)
        x, v = problem.initial()
        with self.assertRaisesRegex(ValueError, 'layer 2'):
            booking.eliminate(problem, [*x[:2], x[2][:, :27], *x[3:]], v)
        update = [(np.zeros_like(u), np.zeros((*u.shape, a.shape[1])))
                  for a, u in zip(x, v, strict=True)]
        with self.assertRaisesRegex(ValueError, 'Finite step'):
            booking.trial(problem, x, v, update, np.inf)
        g, H = update[2]
        update[2] = g, H[:, :, :27]
        with self.assertRaisesRegex(ValueError, 'layer 2'):
            booking.trial(problem, x, v, update, 1.)
