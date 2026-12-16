import copy
import unittest

import numpy as np

from scripts.lc_evidence import feed as f


class CathodeUse(unittest.TestCase):
    def test_known_allocations(self):
        q = np.array([1.0, 2.0, 1.0])
        d = np.array([1.0, 2.0, 2.0])
        u = np.array([0.0, 0.0, 0.5, 1.0])
        n = np.ones(3)
        t = f.Network(q, n, u, 0)
        a = t.limits(d)
        self.assertEqual(a["tight_closed"], (1, 3))
        self.assertAlmostEqual(a["closed"], 0.75)
        self.assertAlmostEqual(a["profile"], 0.5)
        self.assertAlmostEqual(a["free"], 0.2)
        self.assertAlmostEqual(a["physical"], 1.25)
        self.assertLess(f.check_programs(t, d, a, {}), 1e-10)
        b = f.Network(q, n, u, 1)
        self.assertEqual(b.limits(d)["closed"], 1.0)
        self.assertLess(f.check_programs(b, d, b.limits(d), {}), 1e-10)

    def test_disjoint_deficits(self):
        q = np.array([1.0, 8.0, 1.0])
        d = np.array([2.0, 3.0, 2.0])
        t = f.Network(q, np.ones(3) * 2, np.zeros(4), 0)
        a = t.limits(d)
        self.assertGreater(q.sum(), d.sum())
        self.assertAlmostEqual(a["free"], 2 / 7)
        self.assertAlmostEqual(a["closed"], 0.5)
        self.assertLess(f.check_programs(t, d, a, {}), 1e-10)

    def test_combinations(self):
        rng = np.random.default_rng(2026121603)
        for n in [3, 5, 8]:
            for _ in range(3):
                q, extra, d = rng.uniform(0.1, 3.0, (3, n))
                u = rng.uniform(0.0, 0.9, n + 1)
                u[::3] = 0
                last = -1
                for delay in [0, 1, 2]:
                    a = f.Network(q, extra, u, delay)
                    b = a.limits(d)
                    self.assertLess(f.check_programs(a, d, b, {}), 1e-8)
                    self.assertGreaterEqual(b["closed"] + 1e-8, last)
                    last = b["closed"]
                    for mode in [False, True]:
                        self.assertLess(f.confirm_upper(a, 0.7 * d, 0.3 * d, mode, {})[-1], 1e-8)

    def test_salt_and_national_invariance(self):
        row = {
            "lfp": 1,
            "lco": 1,
            "lmo": 1,
            "ncm333": 3,
            "ncm523": 2,
            "ncm622": 1,
            "ncm811": 45,
            "unallocated": 82,
        }
        z = f.basket([row], "low")
        other = copy.deepcopy(row)
        other.update(ncm811=60000, unallocated=4000, lc_output_t=999, P=10, M_t=300)
        np.testing.assert_array_equal(z, f.basket([other], "low"))
        self.assertAlmostEqual(z[1][0], 5 * z[2][0])
        with self.assertRaises(ValueError):
            f.Network(np.ones(3), np.ones(3), np.zeros(3), 0)

    def test_receipt(self):
        r = f.verify()
        self.assertEqual((r["grid"], r["frontiers"]), (2880, 3840))
        a = f.subset(r["book_counts"], cap="fixed_survey")
        self.assertEqual([v["closed_pass"] for v in a], [0, 0, 0])
        self.assertEqual([v["physical_pass"] for v in a], [8, 8, 8])
        self.assertEqual([v["closed_pass"] for v in f.subset(r["book_counts"], cap="total")], [8, 8, 8])
        self.assertEqual([v["closed_pass"] for v in f.subset(r["book_counts"], cap="smelter")], [0, 4, 8])
        self.assertFalse(r["closure_changed"] or r["trade_in_model"])
