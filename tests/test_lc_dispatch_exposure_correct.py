from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_exposure_correct as exposure


def tree_arrays():
    x = [np.zeros((8**i, 27)) for i in range(5)]
    v = [np.zeros((8**i, 32)) for i in range(5)]
    return x, v


class MockTree:
    def __init__(self, operation, measure=None):
        self.operation = operation
        self.meter = measure or (lambda value: 1./(value+1.))
        self.alphas = []
        self.directions = 0

    def measure(self, x, v):
        n = self.meter(v[0][0, 0])
        return dict(limit=n, merit=n, raw=[n]*5, score=[n]*5)

    def eliminate(self, x, v):
        self.directions += 1
        return v[0][0, 0]

    def trial(self, x, v, direction, alpha):
        self.alphas.append(alpha)
        result = [v[0].copy(), *v[1:]]
        result[0][0, 0] = self.operation(direction, alpha)
        return x, result


class ExposureCorrectTests(TestCase):
    def test_reject_full_then_accept_half_and_next_full(self):
        def step(value, a):
            if value == 0. and a == 1.:
                return value
            return value+1.

        model = MockTree(step, lambda value: max(0., 2.-value))
        x, v = tree_arrays()
        X, V, trace, stop = exposure.correct(model, x, v)
        self.assertEqual(stop, 'internal')
        self.assertEqual(model.alphas, [1., .5, 1.])
        self.assertEqual(model.directions, 2)
        self.assertEqual([r['alpha'] for r in trace], [0., .5, 1.])
        self.assertEqual(trace[0], dict(alpha=0., **model.measure(x, v)))
        self.assertEqual(V[0][0, 0], 2.)
        self.assertEqual(v[0][0, 0], 0.)
        self.assertIs(X, x)

    def test_backtracking_exhaustion_retains_initial_measurement(self):
        def step(value, a):
            if a == 1.:
                raise FloatingPointError('Synthetic inadmissible trial')
            return value

        model = MockTree(step)
        x, v = tree_arrays()
        X, V, trace, stop = exposure.correct(model, x, v)
        self.assertEqual(stop, 'backtrack')
        self.assertEqual(model.alphas, [2.**-i for i in range(11)])
        self.assertEqual(trace, [dict(alpha=0., **model.measure(x, v))])
        self.assertIs(X, x)
        self.assertIs(V, v)

    def test_iteration_cap_and_success_on_last_step(self):
        for meter, expected in [(None, 'cap'), (lambda value: max(0., 18.-value), 'internal')]:
            with self.subTest(stop=expected):
                model = MockTree(lambda value, alpha: value+1., meter)
                _, V, trace, stop = exposure.correct(model, *tree_arrays())
                self.assertEqual(stop, expected)
                self.assertEqual(V[0][0, 0], 18.)
                self.assertEqual(model.directions, 18)
                self.assertEqual(len(trace), 19)

    def test_numerical_and_input_failures_are_distinct(self):
        class BrokenDirection(MockTree):
            def eliminate(self, x, v):
                raise np.linalg.LinAlgError('Synthetic singular block')

        model = BrokenDirection(None)
        x, v = tree_arrays()
        _, _, trace, stop = exposure.correct(model, x, v)
        self.assertEqual(stop, 'LinAlgError')
        self.assertEqual(len(trace), 1)
        model = MockTree(None, lambda value: np.nan)
        _, _, trace, stop = exposure.correct(model, x, v)
        self.assertEqual(trace, [])
        self.assertEqual(stop, 'ValueError')
        with self.assertRaisesRegex(ValueError, 'layer 1'):
            exposure.correct(model, x, [v[0], v[1][:, :31], *v[2:]])

    def test_initial_solution_is_accepted_without_direction(self):
        model = MockTree(None, lambda value: 1.e-10)
        _, _, trace, stop = exposure.correct(model, *tree_arrays())
        self.assertEqual(stop, 'internal')
        self.assertEqual(len(trace), 1)
        self.assertEqual(model.directions, 0)
