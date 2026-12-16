import unittest

import numpy as np

from scripts.lc_evidence import branch
from scripts.lc_evidence.record import rows


class ConditionalTreeTest(unittest.TestCase):
    def test_balanced_means(self):
        rows0 = [{"h": 0, "sign": a, "P": p} for a, p in [(1, 8.0), (-1, 6.0), (-1, 5.0), (1, 9.0)]]
        r = branch.tree.delta_pair(rows0, ["P"])[0]
        self.assertEqual((r["plus"], r["minus"], r["base"], r["response"]), (8.5, 5.5, 7.0, 1.5))

    def test_all_layers(self):
        r = branch.verify()
        self.assertFalse(r["parameter_inference"] or r["global_claim"])
        self.assertEqual(sum(t["audited_parents"] for t in r["checks"]), 4680)
        for h, t in enumerate(r["checks"]):
            self.assertEqual(t["law_histories"], 16 ** (h + 1))
            self.assertEqual(t["continuation_branches"], 16 * t["audited_parents"])
            self.assertLessEqual(t["account"]["scalar_audit_gap"], 2e-12)
            self.assertLessEqual(t["account"]["paired_control_gap"], 2e-12)

    def test_bidirectional_averages(self):
        data = rows(branch.SAVED)
        idx = {(r["target"], int(r["h"]), r["variable"]): float(r["base"]) for r in data}
        self.assertEqual(len(idx), len(data))
        gaps = [x - idx["cost", h, k] for (label, h, k), x in idx.items() if label == "demand"]
        np.testing.assert_allclose(gaps, 0, rtol=0, atol=2e-12)
