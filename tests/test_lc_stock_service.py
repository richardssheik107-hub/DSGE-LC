"""Portable tests of frozen D inventory arithmetic and scope, without local trajectories."""
from copy import deepcopy
from itertools import combinations
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.shocks import kernel
from scripts.lc_evidence import stock_service_report as study


class StockService(unittest.TestCase):
    def test_operating_units_and_probability(self):
        p = Parameters()
        self.assertEqual(p.shock_names[:2], ("z_omega", "z_m"))
        np.testing.assert_array_equal(study.BRANCHES, [z for prob, z in kernel(p)])
        self.assertTrue(all(prob == 1/16 for prob, _ in kernel(p)))
        result = study.thresholds(np.array([2.]), np.array([.2]), np.ones((1, 16)))
        for metric, expected in (("now", .1), ("all", .2), ("both_up", .8),
                                 ("demand_up", .4), ("input_up", .4), ("lower_1", 3.2)):
            self.assertAlmostEqual(float(result[metric][0]), expected)

    def test_heterogeneous_weights_and_extrema(self):
        weights = np.linspace(.4, 1.5, 16)[[0, 2, 1, 5, 7, 6, 10, 14, 4, 15, 9, 11, 13, 3, 8, 12]]
        r = study.thresholds(np.ones(1), np.array([.06]), weights[None, :])
        for k in study.K:
            brute = [.06*16 / sum(w) for w in combinations(weights, k)]
            self.assertAlmostEqual(r[f"lower_{k}"][0], min(brute))
            self.assertAlmostEqual(r[f"upper_{k}"][0], max(brute))
        # State-price weighting generally differs from applying 1/probability.
        self.assertNotAlmostEqual(r["both_up"][0], 4*r["all"][0])
        self.assertAlmostEqual(r["both_up"][0], .06*16 / weights[12:].sum())
        self.assertAlmostEqual(r["input_up"][0], .06*16 / weights[[4,5,6,7,12,13,14,15]].sum())

    def test_reject_invalid_thresholds(self):
        for val in (float("nan"), 0., -.1):
            x = np.ones((1, 16))
            x[0, 0] = val
            with self.assertRaises(ValueError):
                study.thresholds(np.ones(1), np.ones(1), x)
            with self.assertRaises(ValueError):
                study.thresholds(np.ones(1), np.array([val]), np.ones((1, 16)))
        with self.assertRaises(ValueError):
            study.thresholds(np.ones(1), np.ones(1), np.ones((1, 15)))

    def test_reject_bad_predecessor(self):
        # Reject an archive claiming inventory at the zero-stock boundary.
        fields = study.run_d.matched.stock.rp.FIELDS
        z = np.ones((30, len(fields)))
        z[:, fields.index("index")] = 0.
        z[:, fields.index("h")] = np.arange(30, 60)
        z[:, fields.index("raw_max")] = 0.
        z[:, fields.index("settlement")] = 0.
        z[:, fields.index("I")] = 0.
        z[11, fields.index("I")] = 1e-4
        with self.assertRaisesRegex(ValueError, "Historical support"):
            study.run_d.evaluate(None, z, np.zeros(29, dtype=int))

    def test_audit(self):
        original = study.validate(study.read(study.OUT))
        self.assertEqual(sum(a["n"] for a in original["arms"]), 51968)
        self.assertEqual(sum(a["successors"] for a in original["arms"]), 831488)
        self.assertEqual(study.PLAN["predecessors"], [33, 61])
        for edit in (lambda v: v["arms"].pop(),
                     lambda v: v["scope"].update(seed=0),
                     lambda v: v["arms"][1]["replay"].update(raw=1e-6),
                     lambda v: v["arms"][2].update(n=7423),
                     lambda v: v["arms"][0]["thresholds"]["both_up"].update(median=.01),
                     lambda v: v["sha256_lf"].clear()):
            wrong = deepcopy(original)
            edit(wrong)
            with self.assertRaises(ValueError):
                study.validate(wrong)


if __name__ == "__main__":
    unittest.main()
