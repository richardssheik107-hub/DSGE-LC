"""Only receipts and disclosed figures are portable; PDFs are not in Git."""

import unittest

from scripts.lc_evidence import project_case as y


class YXBridge(unittest.TestCase):
    def test_line_scenarios(self):
        cases = y.timings()
        self.assertEqual(len(cases), 30)
        for r in cases:
            ok = [t for t in range(20) if r["L1"] + t > 15 and r["L2"] + t <= 19 + r["full_by_month_slack"]]
            self.assertEqual(r["common_R_count"], len(ok))
            self.assertEqual(r["common_R_exists"], bool(ok))

    def test_transfer_is_ytd(self):
        r = y.verify()
        self.assertEqual(r["flows"][1]["opening_revision_fen"], -2)
        self.assertEqual(sum(v["transferred_fen"] for v in r["flows"]), 62363015244)
        self.assertEqual(r["flows"][2]["transferred_fen"], 13782687659)
        self.assertEqual(r["flows"][3]["end_fen"], 0)
        self.assertEqual(
            [v["source"] for v in r["cip"] if v["printed_not_explained_by_rounding"]], ["YX_H121"]
        )

    def test_fixed_capital_only(self):
        r = y.verify()
        a, b, c = r["investment_scales"]
        self.assertEqual(a["per_monthly_t"], 297966)
        self.assertEqual(b["yuan"] - a["yuan"], 80000000)
        self.assertAlmostEqual(c["yuan"], c["per_annual_t"] * 20000)
        self.assertFalse(r["industry_parameters_estimated"])
        self.assertEqual(a["yuan"] + r["components_fen"]["铺底流动资金"] / 100, 532160000)


if __name__ == "__main__":
    unittest.main()
