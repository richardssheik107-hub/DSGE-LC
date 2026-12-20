"""Check design unions independently of policy evaluation or saved audit files."""
import unittest

import numpy as np

from scripts.lc_evidence import firm_prefix


class FirmPrefix(unittest.TestCase):
    def test_short_tape_is_a_prefix_but_not_a_complete_long_tape(self):
        old = ("old_pressure", 1, np.array([[1, 3], [1, 5], [1, 3]]))
        short = ("impact", 1, np.array([[1]]))
        other = ("switch", 1, np.array([[1, 3], [7, 3]], dtype=np.int32))
        low = ("low", 0, np.array([[1, 3]]))
        result = firm_prefix.coverage([old, short, other, low])
        self.assertEqual(result["scope"], "design_only")
        self.assertEqual(result["group_sums"], dict(paths=7, requested=13, distinct_paths=6,
                                                  distinct_prefixes=10))
        self.assertEqual(result["union"], dict(distinct_paths=5, distinct_prefixes=7,
                                              sign_sequences_ignoring_initial=4))
        groups = result["groups"]
        self.assertEqual(groups["impact"]["added_paths"], 1)
        self.assertEqual(groups["impact"]["added_prefixes"], 0)
        self.assertEqual(groups["switch"]["old_pressure_paths"], 1)
        self.assertEqual(groups["switch"]["old_pressure_prefixes"], 2)
        self.assertEqual(groups["low"]["old_pressure_prefixes"], 0)
        reverse = firm_prefix.coverage([low, other, short, old])
        self.assertEqual(reverse["union"], result["union"])
        self.assertEqual(reverse["groups"]["switch"]["old_pressure_prefixes"], 2)

    def test_no_silent_cast_or_duplicate_labels(self):
        for tape in ([[0.5]], [[256]], [[-1]], [[16]], [[]], [1, 2]):
            with self.assertRaises(ValueError):
                firm_prefix.coverage([("toy", 1, tape)])
        with self.assertRaises(ValueError):
            firm_prefix.coverage([("toy", 1, [[1]]), ("toy", 0, [[1]])])

    def test_public_r26_design(self):
        r = firm_prefix.run()
        self.assertEqual(r["group_sums"], dict(paths=696, requested=48176, distinct_paths=696,
                                               distinct_prefixes=25813))
        u = r["union"]
        self.assertEqual((u["distinct_paths"], u["distinct_prefixes"]), (686, 23359))
        groups = r["groups"]
        triple = groups["triples"]
        self.assertEqual(triple["distinct_prefixes"], 23 * (8 + 64 + 512))
        self.assertEqual((triple["old_pressure_paths"], triple["old_pressure_prefixes"]), (10, 667))
        self.assertEqual(sum(g["added_prefixes"] for k, g in groups.items() if k.startswith("release_")), 384)
        for k in ("paths", "prefixes"):
            self.assertEqual(sum(g["added_" + k] for g in groups.values()), u["distinct_" + k])


if __name__ == "__main__":
    unittest.main()
