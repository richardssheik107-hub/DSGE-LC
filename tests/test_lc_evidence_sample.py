import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import sample

KERNEL = np.array(list(itertools.product([-1.0, 1.0], repeat=4)))


class FrozenSampleTests(unittest.TestCase):
    def test_joint_design(self):
        p = Parameters()
        for k in ("cost", "demand"):
            index = p.shock_names.index(sample.PLAN["paired"]["targets"][k])
            items = list(sample.assignment(k, KERNEL, p.shock_names))
            self.assertEqual(len(items), 256)
            for group in range(16):
                pair = items[group * 16 : group * 16 + 16]
                self.assertEqual(sorted(r[-1][0] for r in pair), list(range(16)))
                for a, b in zip(pair[0::2], pair[1::2], strict=True):
                    self.assertEqual((a[3], b[3]), (1, -1))
                    u, v = KERNEL[a[-1]], KERNEL[b[-1]]
                    self.assertEqual(u[0, index] - v[0, index], 2)
                    self.assertEqual(np.sum(u != v), 1)
            self.assertEqual(set(np.concatenate([r[-1][1:] for r in items])), set(range(16)))

    def test_resumable_blocks(self):
        tasks = [(42, 0, j, 0, np.array([j % 16])) for j in range(18)]

        def run(j, _):
            return [{"ok": j}], [{"i": j}] if j == 3 else []

        generated = list(sample.blockwise(tasks, run, {"provenance": "1"}))
        self.assertEqual([len(v[0]) for v in generated], [16, 2])
        self.assertEqual(generated[0][1], [{"i": 3}])
        record = {
            "key": {
                "sources": {"provenance": "1"},
                "first": 0,
                "sequences": [[*s[:-1], s[-1].tolist()] for s in tasks[:16]],
            },
            "rows": generated[0][0],
            "bad": generated[0][1],
        }
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "read_text", return_value="token"),
            patch.object(sample, "read", return_value=record),
            patch.object(sample, "digest", return_value="token"),
        ):
            cached = next(sample.blockwise(tasks, None, {"provenance": "1"}, Path("in_memory")))
            self.assertEqual(generated[0], cached)
            with self.assertRaises(ValueError):
                list(sample.blockwise(tasks, None, {"provenance": "2"}, Path("in_memory")))
            bad = [(42, 0, j, 0, np.array([1])) for j in range(18)]
            with self.assertRaises(ValueError):
                list(sample.blockwise(bad, None, {"provenance": "1"}, Path("in_memory")))

    def test_full_sample(self):
        v = sample.verify()
        self.assertFalse(v["allow_failed_path_deletion"])
        self.assertFalse(v["global_solution"])
        self.assertEqual(sum(x["planned"] for x in v["parts"].values()), 53248)
        for rec in v["parts"].values():
            self.assertLess(rec["max_independent"], 2e-12)
            self.assertEqual(sum(rec["by_worst"].values()), rec["failures"])
            self.assertLessEqual(rec["failed_histories"], rec["trajectories"])
            self.assertEqual(rec["outcomes_per_state"], 16)
            if rec["failures"]:
                self.assertFalse(rec["finite_gate"])
