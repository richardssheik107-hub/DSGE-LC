"""Exact replay and independent synthetic LP checks for #884."""
from fractions import Fraction as F
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_industry_mass_lp as solver


def _unpack(values):
    *nums, den = map(int, values)
    return [F(n, den) for n in nums]


class MassTests(unittest.TestCase):
    def verify(self, lo, hi, A, b):
        data = solver.certify(lo, hi, A, b)
        json.dumps(data, allow_nan=False)
        m, y = (_unpack(data[k]) for k in ('m_exact', 'dual_exact'))
        self.assertEqual((len(m), len(y)), (8, 5))
        self.assertGreaterEqual(min(m+y), 0)
        self.assertEqual(sum(y), 1)
        self.assertTrue(F(lo) <= sum(m) <= F(hi))
        self.assertEqual(sum(map(F, data['dual'])), 1)
        self.assertTrue(F(lo) <= sum(map(F, data['m'])) <= F(hi))
        rows = [[F(float(entry)) for entry in row] for row in A]
        rhs = [F(float(x)) for x in b]
        primal = max(sum(v*a for a, v in zip(row, m))-offset
                     for row, offset in zip(rows, rhs))
        # Every conditional mass endpoint and column is evaluated directly.
        dual = min(sum(v*(F(q)*a-offset) for a, v, offset in zip(col, y, rhs))
                   for q in (lo, hi) for col in zip(*rows))
        self.assertEqual(data['status'], 'kept' if primal <= 0 else 'excluded')
        self.assertEqual(primal, dual)
        self.assertLessEqual(F(data['lower']), dual)
        self.assertGreaterEqual(F(data['upper']), primal)
        self.assertTrue(data['lower'] > 0 if primal > 0 else data['upper'] <= 0)
        return primal

    def test_fixed_mass_nondyadic_boundary(self):
        A = np.zeros((5, 8))
        A[0, 0], A[1, 0] = 3., -3.
        b = np.array([1., -1., 0., 0., 0.])
        self.assertEqual(self.verify(1., 1., A, b), 0)
        out = solver.certify(1., 1., A, b)
        self.assertEqual(_unpack(out['m_exact'])[0], F(1, 3))
        b[0] = np.nextafter(1., 0.)
        self.assertEqual(self.verify(1., 1., A, b), F(1, 2**54))

    def test_mass_endpoint_and_internal_mixture(self):
        A = np.ones((5, 8))
        b = np.zeros(5)
        self.assertEqual(self.verify(.5, 2., A, b), F(1, 2))
        self.assertEqual(self.verify(.5, 2., -A, b), -2)
        A[3:] *= -1.
        b[:3], b[3:] = 1., -1.
        self.assertEqual(self.verify(.5, 2., A, b), 0)
        self.assertEqual(self.verify(.5, 2., 0.*A, 0.*b), 0)

    def test_narrow_slab_and_row_dependencies(self):
        p = np.linspace(.42, .52, 8)
        q = np.linspace(.3, .1, 8)
        z = np.sin(np.arange(8))
        A = np.array([p-.48, q, -q, z, -z])
        b = np.array([0., .18+1.e-8, -.18+1.e-8, 1.e-9, 1.e-9])
        for hi in (.99, .99+1.e-8):
            val = self.verify(.99, hi, A, b)
            self.assertEqual(val, self.verify(.99, hi, A[::-1, ::-1], b[::-1]))

    def test_independent_primal(self):
        rng = np.random.default_rng(884)
        for k in range(35):
            lo, hi = sorted(map(float, rng.uniform(.6, 1.2, 2)))
            if k % 4 == 0:
                hi = lo
            A, b = rng.normal(size=(5, 8)), rng.normal(size=5)
            optimum = self.verify(lo, hi, A, b)
            # Direct epigraph without endpoint mixtures or positive shift.
            mat = np.vstack((np.c_[A, -np.ones(5)], np.r_[np.ones(8), 0.],
                             np.r_[-np.ones(8), 0.]))
            fit = linprog(np.r_[np.zeros(8), 1.], A_ub=mat, b_ub=np.r_[b, hi, -lo],
                          bounds=[(0., None)]*8+[(None, None)], method='highs')
            self.assertTrue(fit.success)
            self.assertAlmostEqual(fit.fun, float(optimum), places=9)

    def test_invalid_witness_or_interrupted_pivot(self):
        for kwargs in [dict(side_effect=ArithmeticError('Forced stop')),
                       dict(return_value=([0]*16, [0]*5, 1, 1, 0))]:
            with patch.object(solver, '_simplex', **kwargs):
                result = solver.certify(.9, 1.1, np.zeros((5, 8)), np.zeros(5))
                self.assertEqual(result['status'], 'unresolved')
                self.assertTrue(result['reason'])

    def test_invalid_input(self):
        A, b = np.ones((5, 8)), np.zeros(5)
        for params in [(0., 1., A, b), (1., .9, A, b), (.1, np.inf, A, b),
                       (.5, .5, A.T, b), (.2, .5, A, b[:3]), (.2, .5, A*np.nan, b)]:
            with self.assertRaises(ValueError):
                solver.certify(*params)
