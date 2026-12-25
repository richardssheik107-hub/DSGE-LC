"""Portable checks for #381, independent of private tree files."""
import unittest

import numpy as np

from scripts.lc_evidence import live_branches_equal as eq, live_branches_equal_audit as test
from scripts.lc_evidence.record import check_hashes, read


class TwoInitialGuesses(unittest.TestCase):
    def test_return_interpolation(self):
        p = [.52, [np.array([[3., 2.]])]]
        q = [.51, [np.array([[7., 2.]])]]
        weight, guess = eq.interpolate(p, q, .515)
        self.assertAlmostEqual(weight, .5)
        np.testing.assert_allclose(guess[0], [[5., 2.]])
        with self.assertRaises(ValueError):
            eq.interpolate(q, p, .515)
        with self.assertRaises(ValueError):
            eq.interpolate(p, q, .5)

    def test_group_metric_requires_first_decision(self):
        zero = [np.zeros((1, 10)), np.zeros((8, 10))]
        version = [v.copy() for v in zero]
        version[1][:, 0] = .4
        self.assertAlmostEqual(test.distance(zero, version, 2)["d"], .4)
        self.assertFalse(test.compare(zero, version, 2, True)["passed"])
        version[0][0, 2] = .3
        self.assertAlmostEqual(test.distance(zero, version, 2)["d"], .5)
        self.assertFalse(test.compare(zero, version, 2, True)["passed"])
        version[0][0, 0] = .1
        self.assertTrue(test.compare(zero, version, 2, True)["passed"])
        self.assertFalse(test.compare(zero, version, 2, False)["passed"])
        self.assertTrue(test.compare(zero, zero, 2, False)["passed"])
        self.assertFalse(test.compare(zero, None, 2, True)["passed"])

    def test_corresponding_collateral_histories(self):
        ix = np.zeros(1, dtype=int)
        for j in range(1, 5):
            ix = test.coupled(ix)
            self.assertEqual(len(ix), 16**j)
            self.assertTrue(np.array_equal(ix[::2], ix[1::2]))
            self.assertEqual(len(np.unique(ix)), 8**j)
            self.assertTrue(np.all(np.bincount(ix) == 2**j))
        # High-collateral branch in the final period, changing only the prior twin.
        self.assertEqual(ix[35], ix[51])
        self.assertNotEqual(ix[35], ix[37])

    def test_intermediate_problem(self):
        r = read(eq.OUT)
        check_hashes(r, test.FILES)
        self.assertEqual(r["lam"], .515625)
        self.assertFalse(r["full_stress"] or r["estimated"])
        self.assertNotIn("scripts/lc_evidence/live_gates.py", r["sha256_lf"])
        for method in ["worker", "shared"]:
            c = r["results"][method]
            self.assertEqual({(z["version"], z["side"]) for z in c["trials"]},
                             {(v, s) for v in "AB" for s in ("first", "return")})
            self.assertEqual(c["passed"], all(z["passed"] for z in c["trials"]+
                                              list(c["separation"].values())+
                                              list(c["reproduction"].values())))
            for z in c["trials"]:
                if not z["passed"]:
                    self.assertTrue("failure" in z or "data" in z)
                    continue
                self.assertEqual(sum(t["n"] for t in z["data"]), 69905)
                for k, line in enumerate(z["data"]):
                    self.assertEqual(line["n"], 16**k)
                    self.assertGreater(line["floor"], 0)
                    self.assertLessEqual(line["settlement"], eq.P["settlement"])
                    self.assertLessEqual(max(line["raw"], line["scaled"], line["ledger"], line["dual"]),
                                         eq.P["raw"])
                    self.assertLessEqual(max(line["transition"], line["matching"]), eq.P["transition"])


if __name__ == "__main__":
    unittest.main()
