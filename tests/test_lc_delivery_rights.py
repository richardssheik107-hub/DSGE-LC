"""Portable stock rights checks; no PDF download or assumed delivery date."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import delivery_rights as rights


class DeliveryRights(unittest.TestCase):
    def test_unmatched_is_not_free_and_versions_are_not_new_observations(self):
        stock = rights.coverage(rights.PLAN["observations"])
        self.assertEqual(len(stock), 6)
        self.assertEqual(stock[0]["unmatched_min_t"], 324.82)
        self.assertEqual(stock[0]["unmatched_min_rounded_t"], 324.81)
        self.assertEqual(stock[1]["sources"], "ronghui+rong23")
        self.assertEqual(sum(x["unmatched_min_t"] == 0 for x in stock), 5)
        for x in stock:
            self.assertEqual(x["free_low_t"], 0)
            self.assertEqual(x["free_high_t"], x["carbonate_t"])
            self.assertEqual(x["unmatched_max_t"], x["carbonate_t"])

    def test_mismatched_order_panel(self):
        for i, j, value in [(0, 4, "597.61"), (0, 7, "20.08"), (4, 6, "2180.13")]:
            records = deepcopy(rights.PLAN["observations"])
            records[i][j] = value
            with self.assertRaises(ValueError):
                rights.coverage(records)

    def test_provision_and_separate_scopes(self):
        data = rights.categories(rights.coverage(rights.PLAN["observations"]))
        self.assertEqual(round(data["rh_provision_wan"], 2), 214.68)
        self.assertEqual(data["tian_named_total_t"], 527.65)
        self.assertEqual(data["tian_raw_test_t"], 182.58)
        self.assertEqual(data["tian_annual_t"], 46.87)

    def test_fee_not_sale_or_severe_penalty(self):
        required = np.array([.002, .003, .06])
        residual, multiplier = rights.ordinary(required, 30, .0001)
        np.testing.assert_allclose(residual, [0, 0, .057])
        np.testing.assert_allclose(multiplier, [2/3, 1, 20])
        x, y = rights.ordinary(required, 30, .0001, 2)
        np.testing.assert_allclose(x, [0, 0, .054])
        np.testing.assert_allclose(multiplier, y)
        for days, rate in [(30, .20), (90, .0001), (30, .01)]:
            with self.assertRaises(ValueError):
                rights.ordinary(required, days, rate)

    def test_scope_and_branch_arithmetic(self):
        r = rights.validate(rights.read(rights.OUT))
        self.assertEqual(r["states"], 7*256*29)
        self.assertEqual(len(r["ordinary"]), 7*4*4)
        self.assertEqual(sum(x["pages"] for x in r["files"]), 43)
        self.assertEqual(sum(x["markers"] for x in r["files"]), 127)
        self.assertTrue(all(v["other_low"] > 0 for v in r["ordinary"]))
        for row in r["ordinary"]:
            for quantile in ("low", "median", "high"):
                self.assertAlmostEqual(row["basis_"+quantile]*row["fee_share"],
                                       row["other_"+quantile]+row["fee_share"])
        for edit in (lambda v: v["orders"].pop(),
                     lambda v: v["ordinary"][0].update(other_low=.001),
                     lambda v: v["files"][0].update(pages=0),
                     lambda v: v.update(realized_penalty_used=True),
                     lambda v: v.update(joint_firm_months_observed=1)):
            wrong = deepcopy(r)
            edit(wrong)
            with self.assertRaises(ValueError):
                rights.validate(wrong)


if __name__ == "__main__":
    unittest.main()
