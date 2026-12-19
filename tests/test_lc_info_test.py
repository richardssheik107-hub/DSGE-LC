"""Portable algebraic identities, disjointness and frozen aggregate checks."""
import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from scipy.special import logsumexp

from scripts.lc_evidence import info_test as study, info_test_oracle as oracle


class Information(unittest.TestCase):
    def test_separation(self):
        self.assertIsNone(study.separation("rho", .45, .65))
        self.assertEqual(study.separation("rho", .45, .651), "continuous")
        self.assertEqual(study.separation("sigma", .0075, .0125), "grid_only")
        self.assertEqual(study.separation("sigma", .0075, .01251), "continuous")
        self.assertTrue(study.certificate(Fraction(27, 10)))
        self.assertFalse(study.certificate(Fraction(29, 10)))

    def test_shared_error(self):
        fs = study.fs
        rng = np.random.default_rng(314159)
        left, right = [fs.raw_load(rng.normal(size=(fs.T, 4, 4)) * .001) for _ in range(2)]
        for name in ("original", "weak", "different_loading", "no_M"):
            l, r, noise, _ = study.PLAN["panels"][name]
            x, y = [fs.observed(raw, (coefficient, fs.LINK[1], noise))
                    for raw, coefficient in [(left, l or 1), (right, r or 1)]]
            if name == "no_M":
                x, y = x[fs.view("PQB")], y[fs.view("PQB")]
            shock, error = (x - y)[:, :fs.SHOCKS], x[:, fs.SHOCKS:]
            direct = np.sum(shock * np.linalg.solve(error @ error.T, shock))
            values = [study.distance(left[:, :, :fs.SHOCKS], right[:, :, :fs.SHOCKS], name, exact)
                      for exact in [False, True]]
            for v in values:
                self.assertAlmostEqual(float(sum(v.values())) / direct, 1., places=12)

    def test_mixture_ratio(self):
        rng = np.random.default_rng(735)
        y = rng.normal(size=(6, 11))
        a = rng.normal(size=(6, 4)) * .2
        check = 0.
        for col in a.T:
            cov = np.eye(6) - np.outer(col, col)
            density = []
            for sign in [-1., 1.]:
                u = y - sign * col[:, None]
                density.append(-.5 * (np.linalg.slogdet(cov)[1] + (u * np.linalg.solve(cov, u)).sum(axis=0)))
            check += logsumexp(density, axis=0) - np.log(2) + .5 * np.sum(y ** 2, axis=0)
        np.testing.assert_allclose(study.correction(a, y), check, atol=1e-12)
        with self.assertRaises(ValueError):
            study.correction(np.eye(6), y)

    def test_exact_partial_oracle(self):
        rng = np.random.default_rng(913)
        for k in [3, 6]:
            a = rng.normal(size=(5, k))
            y = rng.normal(size=(9, 5))
            brute = [-.5 * np.sum((y - a @ np.array(bits)) ** 2, axis=1)
                     for bits in product([-1., 1.], repeat=k)]
            result = oracle.ExactMixture(a).logdensity(y)
            np.testing.assert_allclose(result, logsumexp(brute, axis=0), atol=1.e-12)

    def test_public(self):
        result = study.verify()
        self.assertFalse(result["promote"])
        pairs = {(r["target"], r["panel"]) for r in result["certificates"]
                 if r["minimum_continuous"] and r["exact_below_goal"]}
        self.assertTrue({("rho", "weak"), ("rho", "no_M"), ("sigma", "no_M")} <= pairs)
        self.assertFalse(("rho", "original") in pairs)
        self.assertEqual(oracle.verify()["n"], 16384)
