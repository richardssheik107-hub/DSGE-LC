import unittest
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import stress


class LongPaths(unittest.TestCase):
    def test_schedule_preserves_repeated_signs(self):
        x = list(stress.paths(SimpleNamespace(branch_count=16)))
        self.assertEqual(len(x), 28)
        self.assertTrue(all(len(v) == 69 for _, _, v in x))
        self.assertEqual([s[0] for _, _, s in x[12:20]], list(range(1, 16, 2)))
        self.assertTrue(
            np.array_equal(np.stack([s for _, _, s in x[12:20]]), np.stack([s for _, _, s in x[20:]]) + 1)
        )
        self.assertEqual(len(set(np.concatenate([s for _, _, s in x[:12]]))), 16)

    def test_preserve_failed_cases(self):
        r = stress.verify()
        self.assertFalse(r["finite_original_gate"])
        self.assertFalse(r["global_feasibility_claimed"])
        self.assertLess(r["scope"]["iid"]["max_raw"], 1e-8)
        for tag in ("constant_tight", "constant_loose"):
            fold = r["scope"][tag]
            self.assertEqual(fold["failures"], 365)
            self.assertEqual(fold["domain_errors"], 0)
            self.assertEqual(fold["min_h_failure"], 14)
            self.assertGreater(min(fold["min_slacks"].values()), 0)
            self.assertEqual(sum(fold["by_worst"].values()), fold["failures"])
            self.assertEqual(fold["paths_with_failure"], 8)
