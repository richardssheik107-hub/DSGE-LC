"""Frozen-bill identities, linear support and independent release validation."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import feed_invoice_bound as ib, feed_transfer_read as tr
from scripts.lc_evidence.record import read


class Invoices(unittest.TestCase):
    def test_cost(self):
        v = ib.cost.validate(read(ib.cost.OUT))
        n = 0
        for k, r in v["cases"].items():
            self.assertAlmostEqual(r["anchor"]["gap"], .02318380475264481, places=10)
            for item in r["groups"].values():
                b = item["summary"]
                n += b["gap"]["n"]
                self.assertEqual(b["gap"]["above"], b["gap"]["n"])
                self.assertGreater(b["margin"]["lo"], .036)
                self.assertLess(b["margin"]["hi"], .046)
                avg = lambda k: b[k]["avg"]
                self.assertAlmostEqual(avg("advance"), avg("point")+avg("rush")+avg("store"))
                self.assertAlmostEqual(avg("risk_neutral_gap") + avg("risk"), avg("gap"))
                self.assertAlmostEqual(avg("benefit_at_due") * .99, avg("gap"))
        self.assertEqual(n, 11104)
        wrong = copy.deepcopy(v)
        wrong["cases"][k]["groups"]["second"]["summary"]["point"]["avg"] += .01
        with self.assertRaises(ValueError):
            ib.cost.validate(wrong)

    def test_support(self):
        v = ib.validate(read(ib.OUT))
        for record in v["cases"].values():
            q = np.array(record["terms"])
            self.assertEqual(q.shape, (120, 4))
            for n in ib.PLAN["dates"]:
                b = record["support"][str(n)]
                worst = np.sum(np.minimum(q[:n], -q[:n]))
                self.assertAlmostEqual(b["lo"], record["ref"]+worst)
                self.assertAlmostEqual(b["sd"]**2, float(np.sum(q[:n]**2)))
                self.assertGreater(b["lo"], .019)
            self.assertLess(b["excluding_charge"], 0.)
            self.assertGreater(record["support"]["12"]["excluding_charge"], 0.)

    def test_transferred_holdout_and_first_failure(self):
        v = tr.validate(read(tr.OUT))
        for k, r in v["cases"].items():
            outcome = r["updated"]
            self.assertTrue(outcome["iid"])
            self.assertFalse(outcome["all_paths"])
            self.assertEqual(sum(outcome["groups"][g]["batch"]["passed"] for g in
                                 ("impact", "matched", "second", "holdout", "fresh")), 6616)
            for g in ("constant", "turn"):
                self.assertFalse(outcome["groups"][g]["passed"])
            self.assertEqual(len(r["misses"]), int(k.endswith("_direct")))
            if r["misses"]:
                failure, = r["misses"]
                self.assertTrue(failure["valid"] and failure["same_shock"])
                self.assertEqual((failure["path"], failure["date"]), (8, 71))
                self.assertGreater(failure["before"], 1.e-8)
                self.assertLess(failure["after"], 3.e-9)


if __name__ == "__main__":
    unittest.main()
