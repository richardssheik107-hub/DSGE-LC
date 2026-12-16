import copy
import itertools
import random
from unittest import TestCase

from scripts.lc_evidence import external as e


class BorderTest(TestCase):
    def test_source_differences_retained(self):
        r = e.src.book_trade([2, 9, 3, 6, 30, 5, 3, 21])
        self.assertEqual((r["x"], r["x_from_price"], r["x_inconsistent"]), (2, 3, True))
        with self.assertRaises(ValueError):
            e.src.book_trade([2, 9, 3, 6, 30, 5, 2, 21])

    def test_bookkeeping(self):
        r = e.accounting(8, 2, 86, 23, 10)
        self.assertEqual([r["border"], r["domestic"], r["gap"]], [63, 60, -3])
        self.assertEqual(r["import_side"] + r["export_side"], r["gap"])
        for p in [(63, 0, 0, 1), (0, -70, 0, 0.9), (52, 10, 20, 0.9)]:
            d = e.counterpart(60, 63, -3, *p)
            for value in d.values():
                self.assertAlmostEqual(value, 0)
        self.assertNotEqual(e.counterpart(60, 63, 0, 63, 0, 0, 1)["domestic_budget"], 0)
        self.assertNotEqual(e.counterpart(60, 63, -3, 0, 0, 0, 1)["external_budget"], 0)
        with self.assertRaises(ValueError):
            e.counterpart(0, 0, 0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            e.accounting(1, 0, 1, 0, 1)

    def test_gross_can_fail_when_net_matches(self):
        p = e.envelope(2, 1, 3, 2, 1, 1, 1, 1)
        self.assertTrue(p["net_ok"])
        self.assertFalse(p["gross_overlap"])
        self.assertFalse(p["gross_ok"])
        q = e.envelope(2, 1, 2, 1, 1, 1, 1, 1)
        self.assertTrue(q["gross_overlap"])
        self.assertTrue(q["gross_ok"])
        with self.assertRaises(ValueError):
            e.envelope(2, 1, 3, 2, 1, 3, 1, 1)

    def test_multiple_scales(self):
        self.assertEqual(e.overlap([(1, 2), (2, 4), (2, 1)])["unavoidable"], 1)
        self.assertTrue(e.overlap([(1, 2), (2, 4)])["common_scale"])
        rng = random.Random(715)
        for n in range(1, 8):
            points = []
            for i in range(n):
                r = {}
                for k in ("import", "export"):
                    r[k + "_lo"], r[k + "_hi"] = sorted(rng.randint(1, 5) for _ in range(2))
                points.append(r)
            # Enumerate every subset independently. Allow closed endpoints to touch.
            best = 0
            for size in range(1, n + 1):
                for part in itertools.combinations(points, size):
                    if all(
                        max(q[t + "_lo"] for q in part) <= min(q[t + "_hi"] for q in part)
                        for t in ("import", "export")
                    ):
                        best = max(best, size)
            self.assertEqual(e.rectangles(points), n - best)

    def test_cancellation(self):
        def f(i, q):
            r = e.accounting(3, 1, 30, 10, q)
            return {**r, "month": i, "abs_relative": abs(r["gap"]) / 20, "resource_ratio": r["gap"] / 30}

        z = e.summarize([f(1, 11), f(2, 9)])
        self.assertEqual(z["signed_over_net"], 0)
        self.assertEqual(z["offset_across_months"], 1)
        self.assertAlmostEqual(z["median_abs_relative"], 0.1)

    def test_aggregates_and_failure_counts(self):
        r = e.verify()
        self.assertEqual((r["ledger_rows"], r["interval_rows"]), (1116, 1186))
        result = next(
            a for a in r["aggregate"] if a["window"] == "product_book" and a["price"] == "battery"
        )
        self.assertAlmostEqual(result["offset_across_months"], 0.9247656193)
        self.assertAlmostEqual(result["median_abs_relative"], 0.1263652898)
        self.assertEqual(
            [
                t["two_scales_unavoidable"]
                for t in r["bounds"]
                if t["window"] == "common_lags" and t["source"] == "un"
            ],
            [39, 32, 20, 6, 3],
        )
        z = copy.deepcopy(r)
        z["bounds"][0]["two_scales_unavoidable"] = 99
        with self.assertRaises(ValueError):
            e.check(z)
