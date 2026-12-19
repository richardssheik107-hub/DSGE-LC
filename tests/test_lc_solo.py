"""Portable tests for conditional single-parameter diagnostics."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import solo_recovery as solo


class Solo(unittest.TestCase):
    def test_design(self):
        fs = solo.fs
        self.assertEqual(fs.T, 35)
        self.assertEqual(solo.PLAN["masks"], {k: len(v) for k, v in fs.DATES.items()})
        self.assertEqual(solo.point("rho", 0.825), (0.825, 0.01, 0., 0.))
        self.assertEqual(solo.point("sigma", 0.009375), (0.75, 0.009375, 0., 0.))
        for k, vals in solo.PLAN["holdouts"].items():
            self.assertNotIn(vals[-1], fs.PLAN[k])
            self.assertTrue(set(vals[:-1]).issubset(fs.PLAN[k]))
        seeds = solo.PLAN["seeds"]
        prior = solo.domains.PLAN["holdout"]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertFalse(set(seeds) & set(fs.PLAN["seeds"] + prior["errors"] + prior["iid"]))
        self.assertEqual(len(fs.method_link("PQBM_profile")), 27)

    def test_score(self):
        # Use exact threshold values. Lower/upper hits can occur on the grid edges.
        x = np.array([.65] * 8 + [.60, .95])[:, None]
        row, _, hit, edge = solo.score("rho", x, .75)
        self.assertEqual(int(hit.sum()), 8)
        self.assertEqual(int(edge.sum()), 1)
        self.assertTrue(row["passed"])
        x[8] = .45
        self.assertFalse(solo.score("rho", x, .75)[0]["passed"])
        x[8] = np.nan
        row = solo.score("rho", x, .75)[0]
        self.assertEqual(row["near"], .8)
        self.assertEqual(row["failures"], 1)
        self.assertFalse(row["passed"])
        y = np.array([.005, .0075, .01, .0125, .015])[:, None]
        row, _, hit, edge = solo.score("sigma", y, .01)
        self.assertAlmostEqual(row["rmse"], np.sqrt(.125))
        np.testing.assert_array_equal(hit, [False, True, True, True, False])
        _, _, hit, edge = solo.score("sigma", y, .0125)
        self.assertTrue(hit[-1] and edge[-1])

    def test_wealth_means(self):
        fs = solo.fs
        # Differencing removes a constant in P, Q and M. B remains in levels.
        expected = np.zeros(116)
        expected[fs.SLICES["B"]] = 1.0
        np.testing.assert_allclose(solo.observed_mean(np.ones((3, fs.T)), fs.LINK), expected)
        delta = np.arange(3 * fs.T).reshape(3, fs.T)
        mean = solo.observed_mean(delta, fs.LINK)
        np.testing.assert_allclose(mean[fs.SLICES["M"]], .5)
        np.testing.assert_allclose(solo.observed_mean(delta, solo.NO_FEEDBACK)[fs.SLICES["M"]], 0)

    def test_candidate_selection(self):
        # Independent direct inversion on a small, artificial coefficient bank.
        fs = solo.fs
        rng = np.random.default_rng(17)
        data = rng.normal(size=(116, 3)) * .01
        shifts = np.array([0., -.001, .001])
        bank, means, losses = {}, {}, []
        for x in fs.PLAN["rho"]:
            key = solo.point("rho", x)
            bank[key] = rng.normal(size=(fs.T, 4, 4)) * .001
            means[key] = rng.normal(size=(3, fs.T))
            mat = fs.observed(fs.raw_load(bank[key]))
            cov = mat @ mat.T
            dy = data - shifts * solo.observed_mean(means[key], fs.LINK)[:, None]
            losses.append(np.linalg.slogdet(cov)[1] + np.sum(dy * np.linalg.solve(cov, dy), axis=0))
        actual = solo.fit("rho", "PQBM_known", bank, means, data, shifts)
        np.testing.assert_array_equal(actual[:, 0], np.asarray(fs.PLAN["rho"])[np.argmin(losses, axis=0)])
        with patch.object(fs, "criterion", side_effect=[
            (np.array([0., np.nan if i == 2 else 1., -i]), None, None)
            for i in range(len(fs.PLAN["rho"]))
        ]):
            fit = solo.fit("rho", "PQBM_known", bank, means, data, shifts)
        self.assertEqual(fit[0, 0], min(fs.PLAN["rho"]))
        self.assertTrue(np.isnan(fit[1]).all())
        self.assertEqual(fit[2, 0], max(fs.PLAN["rho"]))
