"""Coverage and origin accounting must remain simultaneous."""

import copy
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import allocation_cover as a


class JointStocks(TestCase):
    def test_terminal_identity(self):
        # 8 domestic + 3 net foreign, starting stock 1, final stock >=1.
        # 8 named tonnes. At c=1/2 and k=1 at least half a tonne is imported.
        m = a.origin.Origin([8], [4], [1], [1, 1])
        d = np.array([8.0]) / m.scale
        for fixed in (False, True):
            v = a.Ledger(m, d, 0, fixed)
            self.assertAlmostEqual(v.solve(0.5, 1)[0], 0.5 / 8)
            self.assertAlmostEqual(v.solve(0.5, 2)[0], 0)
            self.assertAlmostEqual(v.solve(0.5)[0], 2 if fixed else 1.5)
            self.assertAlmostEqual(v.solve(0.5)[0], a.reduced(m, d, 0, fixed, 0.5)[0])
            self.assertAlmostEqual(v.solve(0)[0], 3.0)
            self.assertAlmostEqual(v.solve(1)[0], 1.0)
            with self.assertRaises(ValueError):
                v.solve(1.01, 1)

    def test_impossible_even_with_unlimited_ending_stock(self):
        m = a.origin.Origin([4], [3], [0], [1, 1])
        d = np.array([6.0]) / m.scale
        p = a.Ledger(m, d, 0, True)
        self.assertIsNone(p.solve(1)[0])
        self.assertIsNone(a.reduced(m, d, 0, True, 1)[0])
        self.assertAlmostEqual(p.solve(1, 100)[0], 1 / 6)
        self.assertAlmostEqual(a.Ledger(m, d, 0, False).solve(1)[0], 2.0)

    def test_monthly_restriction_can_bind(self):
        m = a.origin.Origin([1, 10], [5, 1], [0, 0], [1, 1, 1])
        d = np.array([5.0, 1.0]) / m.scale
        self.assertEqual(a.endpoint(m, d, True, 1, 1), 0)
        self.assertAlmostEqual(a.Ledger(m, d, 0, True).solve(1, 1)[0], 0.5)
        self.assertIsNone(a.reduced(m, d, 0, True, 1)[0])

    def test_dated_elimination(self):
        rng = np.random.default_rng(4321)
        for i in range(24):
            q = rng.uniform(3, 8, 6)
            s = rng.uniform(0.4, 2.5, 7)
            m = a.origin.Origin(q, rng.uniform(1, 4, 6), rng.uniform(0, 1, 6), s)
            d = rng.uniform(2, 8, 6) / m.scale
            h = i % 3
            fixed = bool(i % 2)
            c = a.C[i % len(a.C)]
            v = a.Ledger(m, d, h, fixed)
            k, err, _ = v.solve(c)
            k2, err2 = a.reduced(m, d, h, fixed, c)
            a.compare(k, k2)
            if k is not None:
                self.assertLess(max(err, err2), 1e-8)
                self.assertLess(v.solve(c, k)[0], 1e-8)
            if h == 0:
                self.assertEqual(v.solve(0)[0] is None, a.stock_cover.backward(m, d, fixed)[0] is None)

    def test_record(self):
        r = a.verify()
        self.assertEqual((r["grid"], r["levels"]), (14400, 2400))
        self.assertGreater(r["above_endpoint"], 0)
        self.assertGreater(r["threshold_infeasible"], 0)
        z = copy.deepcopy(r)
        z["summaries"][1]["lower_by_k"][0][1] = -0.1
        with self.assertRaises(ValueError):
            a.check(z)
