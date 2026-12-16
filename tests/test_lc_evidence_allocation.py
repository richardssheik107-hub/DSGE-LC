"""The total, named use and unassigned remainder must share one ledger."""

import copy
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import allocation as a


class JointBalances(TestCase):
    def test_foreign_remainder(self):
        m = a.origin.Origin([8], [3], [1], [0, 0])
        d = np.array([8.0]) / m.scale
        p = a.Joint(m, d, 0)
        row = {"alpha": p.alpha, "named": [0, 3 / 8], "national": [0.2, 0.3]}
        self.assertAlmostEqual(a.rest(row, 0)[0], 1)
        self.assertIsNone(a.rest(row, 0.5))
        for cap in np.linspace(0, 1, 18):
            x, err = p.direct(cap)
            self.assertLess(err, 1e-8)
            self.assertAlmostEqual(x, (1 - cap) / 4)
            self.assertAlmostEqual(x, a.ceiling(row, cap))
        for x, y in a.vertices(**row):
            err, w = p.witness(x, y)
            self.assertLess(err, 1e-8)
            self.assertAlmostEqual(w["other_foreign"].sum(), y * 2 / m.scale)
        with self.assertRaises(ValueError):
            p.witness(0, 0)

    def test_earlier_output_and_empty_capacity(self):
        m = a.origin.Origin([4, 4], [1, 1], [0, 0], [0, 0, 0])
        d = np.array([2, 7]) / m.scale
        self.assertIsNone(a.Joint(m, d, 0).direct(1)[0])
        self.assertAlmostEqual(a.Joint(m, d, 1).direct(1)[0], 1 / 9)
        self.assertAlmostEqual(a.Joint(m, d, 1).direct(0)[0], 2 / 9)
        a.fifo(np.array([4, 5]), np.array([2, 7]), 1)
        with self.assertRaises(ValueError):
            a.fifo(np.array([4, 5]), np.array([2, 7]), 0)
        with self.assertRaises(ValueError):
            a.fifo(np.array([1, 8]), np.array([2, 7]), 1)
        with self.assertRaises(ValueError):
            a.Joint(m, m.a, 1)
        with self.assertRaises(ValueError):
            a.vertices(0, [0, 0.7], [0.6, 0.8])
        self.assertIsNone(a.ceiling({"alpha": 0.5, "named": [0, 0.1], "national": [0.4, 0.55]}, 0.2))

    def test_not_a_generic_sufficiency_claim(self):
        # Imports arrive only on date two, with no space for carry.
        # The mandatory assignment on that date is fixed.
        m = a.origin.Origin([6, 1], [0, 5], [0, 0], [0, 0, 0])
        model = a.Joint(m, np.array([2, 1]) / m.scale, 0)
        self.assertIsNone(model.direct(0.25)[0])
        with self.assertRaises(ValueError):
            model.witness(1, 2 / 9)

    def test_ledger_regression(self):
        r = a.verify()
        self.assertEqual((r["settings"], r["vertices"], r["direct_tests"]), (240, 1176, 1200))
        v = a.feed.subset(r["summary"], window="book", lag=0, basis="issuer")[0]
        self.assertEqual(v["possible_without_imports"], 8)
        np.testing.assert_allclose(v["other_min_if_none"], [0.86065884, 0.96877829], atol=1e-8)
        np.testing.assert_allclose(v["min_named_by_cap"][2], [0.08722690, 0.09816042], atol=1e-8)
        z = copy.deepcopy(r)
        z["polygons"][0] = z["polygons"][1]
        with self.assertRaises(ValueError):
            a.check(z)
