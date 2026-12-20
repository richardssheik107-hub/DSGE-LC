"""Check ownership boundaries even when inventory arithmetic closes."""
import unittest

from scripts.lc_evidence import title_filing as filing
from scripts.lc_evidence.record import read


class TitleFiling(unittest.TestCase):
    def setUp(self):
        self.report = read(filing.REPORT)

    def test_annual_closure_and_scope(self):
        filing.validate(self.report)
        self.assertEqual([x["output"] for x in self.report["annual"]], [43732.32, 268.32])
        self.report["annual"][1]["flow_scope"] = "含代加工"
        with self.assertRaises(ValueError):
            filing.validate(self.report)

    def test_unbalanced_and_unknown_stock(self):
        row = self.report["annual"][1]
        row["sales"] += 1
        with self.assertRaises(ValueError):
            filing.validate(self.report)
        row["output"] += 1  # adding matching flows leaves accounting unchanged
        filing.validate(self.report)
        row["inventory_title_split"] = 0.0
        with self.assertRaises(ValueError):
            filing.validate(self.report)

    def test_blank_does_not_mean_observed_zero(self):
        row = self.report["rockwood"][0]
        self.assertEqual(row["year"], 2018)
        row["buyback_t"] = 0
        with self.assertRaises(ValueError):
            filing.validate(self.report)

    def test_ore_residual_and_contract_ratio(self):
        row = self.report["rockwood"][1]
        for field in ("unfilled_ex_buyback_t", "buyback_ore_t", "ore_held_t"):
            with self.subTest(field=field):
                old = row[field]
                row[field] += 1
                with self.assertRaises(ValueError):
                    filing.validate(self.report)
                row[field] = old

    def test_no_monthly_upgrade(self):
        self.report["monthly_joint_series"] = True
        with self.assertRaises(ValueError):
            filing.validate(self.report)


if __name__ == "__main__":
    unittest.main()
