"""Whole trajectories are the sampling units for finite-horizon risk."""

import unittest

import numpy as np

from scripts.lc_evidence import horizon as h


class Horizon(unittest.TestCase):
    def test_whole_path_upper(self):
        self.assertAlmostEqual(h.upper(512, 0, 0.05), 1 - 0.05 ** (1 / 512), 13)
        self.assertAlmostEqual(h.upper(2, 1, 0.05), 0.95**0.5, 13)
        self.assertEqual(h.upper(5, 5, 0.05), 1)
        for args in [(0, 0, 0.05), (4, -1, 0.05), (4, 5, 0.05), (4, 0, 0), (4, 4, 1)]:
            with self.assertRaises(ValueError):
                h.upper(*args)

    def test_paths(self):
        v = np.concatenate([h.paths(s) for s in h.PLAN["seeds"]])
        self.assertEqual(v.shape, (512, 69))
        self.assertEqual(len(np.unique(v, axis=0)), 512)
        self.assertEqual(set(v.ravel()), set(range(16)))
        np.testing.assert_array_equal(v[:64], h.paths(h.PLAN["seeds"][0]))

    def test_censored_and_recovered(self):
        def row(i, ok=True, dom=False):
            return {
                "h": i,
                "domain": dom,
                "accepted": ok,
                "raw_max": 98 if not ok else 1.0e-11,
                "worst": "E35",
                "wealth": 1,
                "cI_rel": 1,
                "cF_rel": 1,
            }

        with self.assertRaises(ValueError):
            h.trajectory([row(0)], 1, 1, 2)
        with self.assertRaises(ValueError):
            h.trajectory([row(0), row(2)], 1, 1, 2)
        self.assertFalse(h.trajectory([row(0), row(1, False, True)], 1, 1, 5)["passed"])
        v = [row(0), row(1, False), row(2)]
        self.assertTrue(h.trajectory(v, 1, 1, 0)["passed"])
        self.assertEqual(h.trajectory(v, 1, 1, 2)["first"], 1)
        self.assertFalse(h.trajectory(v, 1, 1, 2)["passed"])

    def test_receipt(self):
        v = h.verify()
        self.assertEqual(v["visited"], 512 * 69)
        self.assertEqual(v["failed_paths"], 0)
        self.assertTrue(v["all_new_paths_pass"])
        self.assertLess(v["max_raw"], h.PLAN["tolerance"])
        self.assertFalse(v["stress_pass"] or v["global"] or v["formal_estimation"])
        self.assertGreater(v["upper_failure_probability"], 0.005)
