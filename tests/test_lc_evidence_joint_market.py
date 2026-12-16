import unittest
from itertools import combinations

import numpy as np

from scripts.lc_evidence import joint_market as j


def bar(age, f, flag="in_range"):
    return {
        "trade_date": "2025-03-01",
        "expiry_rule_proxy": f"2025-03-{age + 1:02d}",
        "volume": 100,
        "calendar_days_left": age,
        "contract": f"id{age}",
        "close_price": f,
        "settlement_price": f - 0.1,
        "settlement_flag": flag,
    }


class Joint(unittest.TestCase):
    def test_bracketed(self):
        vals = [bar(4, 150), bar(6, 101), bar(17, 106)]
        r = j.select(vals, "2025-03-01", "2025-03-16", 100)
        self.assertEqual(r["Fmax"], 106)
        self.assertEqual((r["lo_age"], r["hi_age"]), (6, 17))
        self.assertEqual(j.select(vals, "2025-03-01", "2025-03-07", 100)["Fmax"], 101)
        self.assertIsNone(j.select(vals[:2], "2025-03-01", "2025-03-16", 100)["Fmax"])
        vals[1]["settlement_flag"] = "outside_range"
        self.assertEqual(j.select(vals, "2025-03-01", "2025-03-16", 100)["status"], "settle_flag")
        vals[1]["settlement_flag"] = "in_range"
        vals[2]["volume"] = 0
        self.assertEqual(j.select(vals, "2025-03-01", "2025-03-16", 100)["status"], "inactive")

    def test_tight(self):
        self.assertEqual(j.cut(100.0, 110.0, 1.0, 1.0), 0.0)
        p, f, a, b = 125.0, 119.0, 0.99, 1.005
        e = j.cut(p, f, a, b) * 1e-4
        self.assertAlmostEqual(p * (1 - e), a * b * f * (1 + e))

    def test_endpoint_exclusions(self):
        g = {0: (0.1, 0.3), 1: (0.3, 0.8), 2: (0.9, 1.0), 3: (0.8, 0.7)}
        self.assertEqual(j.exclusions((0, 1), g), (2, 3))
        self.assertIsNone(j.exclusions((0.7, 0.5), {}))

    def test_all_subsets(self):
        gen = np.random.default_rng(961)
        for _ in range(9):
            q, d = gen.uniform(0.5, 1.8, (2, 5))
            U = gen.uniform(0, 2, 6)
            a = 0.99
            ix = list(range(1, 6))
            b, e = j.single_intervals(q, d, U, a, ix)
            result = j.exclusions(b, e)
            empty = 0 if result is not None else None
            min_skip = None
            for n in range(6):
                for keep in combinations(ix, n):
                    caps = np.array(U)
                    caps[list(keep)] = 0.0
                    x = j.mat.bounds(q, d, caps, a)
                    if x["constant"]:
                        min_skip = 5 - n
            self.assertEqual(None if empty is None else len(result), min_skip)
            self.assertEqual(j.integer_check(q, d, U, a, ix), min_skip)

    def test_scope(self):
        r = j.verify()
        self.assertEqual(r["mixed_integer_programs"] * 4, r["independent_programs"])
        self.assertFalse(r["sufficient_for_equilibrium"])
        self.assertFalse(r["official_futures_verified"])
        self.assertTrue(all(x["constant"] <= x["constant_allow_one_exception"] for x in r["summary"]))
