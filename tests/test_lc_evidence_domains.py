import itertools
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import domains, sample


class ReauditTests(unittest.TestCase):
    def test_old_vs_fresh(self):
        eps = np.asarray(list(itertools.product([-1.0, 1.0], repeat=4)))
        names = Parameters().shock_names
        seeds = []
        for name in sample.KINDS:
            old = list(domains.draws(name, eps, names))
            new = list(domains.draws("fresh_" + name, eps, names))
            self.assertEqual(len(old), len(new))
            for task in (old, new):
                seeds.extend(sorted({row[0] for row in task}))
                self.assertEqual((len(task), len(task[0][-1])), domains.size(name))
                self.assertEqual(set(np.concatenate([row[-1][1:] for row in task])), set(range(16)))
            self.assertFalse(np.array_equal(old[0][-1][1:], new[0][-1][1:]))
            if name != "iid":
                j = names.index(sample.PLAN["paired"]["targets"][name])
                for n in range(0, len(new), 16):
                    batch = new[n : n + 16]
                    self.assertEqual(sorted(int(row[-1][0]) for row in batch), list(range(16)))
                    for a, b in zip(batch[::2], batch[1::2], strict=True):
                        d = eps[a[-1]] - eps[b[-1]]
                        self.assertEqual(np.count_nonzero(d), 1)
                        self.assertEqual(d[0, j], 2.0)
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_stress_design(self):
        cases = list(domains.draws("corners", None, None))
        self.assertEqual({int(t[-1][0]) for t in cases}, set(range(16)))
        for item in cases:
            self.assertEqual(len(set(item[-1])), 1)
        rows = [
            {"h": t, "raw_max": 0.0, "domain": "", "accepted": t != 25}
            for t in range(69)
            for _ in range(16)
        ]
        v = domains.prefix(rows, "corners")
        self.assertEqual([z["passed"] for z in v], [z["h"] < 25 for z in v])
        self.assertFalse(domains.prefix(rows[:20], "corners")[-1]["passed"])

    def test_pass_independent_of_stress(self):
        v = domains.verify()
        p = v["parts"]
        self.assertEqual(
            v["fresh_samples_passed"], all(p["fresh_" + k]["finite_gate"] for k in sample.KINDS)
        )
        self.assertEqual(v["old_sequences_passed"], all(p[k]["finite_gate"] for k in sample.KINDS))
        self.assertEqual(v["all_constant_sequences_passed"], p["corners"]["finite_gate"])
        self.assertEqual(sum(s["planned"] for s in p.values()), 107600)
        self.assertFalse(v["global_verification"] or v["stationary_distribution"] or v["formal_estimation"])
        self.assertEqual(len({r["policy"] for r in p.values()}), 1)
