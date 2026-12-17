"""Portable checks for the aggregate release. No private observations required."""
import unittest
from collections import Counter
from urllib.parse import urlsplit

from scripts.lc_evidence import supplement_20261217 as mod
from scripts.lc_evidence.record import ROOT, VERIFY, read, rows, digest


class SupplementChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = read(VERIFY / "lc_evidence_supplement_20261217.json")

    def test_public_material(self):
        p = ROOT / "references/lc_phase1_supplement_sources_20261217.csv"
        self.assertEqual(digest(p, True), "7b0b245ea11652692612dea107b2b593ec1e671b53ddbfd7d233e0b2b17329b0")
        self.assertEqual(digest(mod.SNAP, True), self.info["baseline"])
        self.assertEqual(digest(ROOT/"scripts/lc_evidence/supplement_20261217.py", True), self.info["code_lf"])
        src = rows(p)
        self.assertEqual(len(src), len({r["url"] for r in src}))
        self.assertEqual(len(src), 562)
        for row in src:
            self.assertRegex(row["sha256"], "^[0-9a-f]{64}$")
            url = urlsplit(row["url"])
            self.assertFalse(url.username or url.password)
            self.assertIn(url.scheme, ("http", "https"))
        hosts = Counter(urlsplit(x["url"]).hostname for x in src)
        self.assertEqual((hosts["cif.mofcom.gov.cn"], hosts["www.guoshengqh.com"]), (420, 66))
        self.assertEqual(hosts["comtradeapi.un.org"], 27)
        self.assertEqual(sum(r["status"]=="no_rows" for r in src), 10)

    def test_overlaps(self):
        s = self.info
        self.assertEqual(sum(s["ore_counts"].values()), 69)
        self.assertEqual(s["ore_counts"]["review_conflict"], 3)
        self.assertEqual(s["ore_covered_months"], ["2021-07", "2025-09"])
        self.assertEqual(s["new_common"], ["2023-10"])
        self.assertEqual(s["prior_common"] + len(s["new_common"]), s["has_common"])
        self.assertEqual((s["has_common"], s["survey_months"], s["paired_reports"]), (32, 29, 86))
        self.assertEqual(sum(s["cost_month_coverage"].values()), s["valid_cost_only_days"])
        self.assertEqual(sum(s["cost_checks_by_vintage"].values()), s["cost_vintages"])
        self.assertEqual((s["cost_distinct_days"], s["valid_cost_only_days"]), (145, 139))
        self.assertEqual(s["mirror"], dict(reported=13, aggregate=4, no_row=1))
        self.assertEqual(s["cn_un_months"], 0)
        self.assertFalse(s["estimated"] or s["frozen_panel_changed"])

    def test_coverage_is_not_authentication(self):
        a, f, c = (self.info[k] for k in ("ash", "fixed", "firms"))
        self.assertEqual([a[k] for k in ("core_fridays","n_core_with_report","n_core_ash_date_numeric")],
                         [152, 142, 141])
        self.assertEqual(a["n_core_ash_date_numeric"], a["n_core_ash_level_and_rate_agree"])
        self.assertEqual([a[k] for k in ("n_available_all_prior", "n_available_final_prior",
                                         "n_available_latest", "absolute_price_asof_confirmed")], [17,19,21,0])
        self.assertEqual(f["margin_same_report"] + f["separate_rule"], f["dates"])
        self.assertEqual((f["margin_same_report"], f["end_dates"]), (38,21))
        self.assertFalse(f["authenticated_exchange_series"])
        self.assertEqual(c, dict(quarters=15, inventory_discrepancies=["2024Q1"]))

    def test_no_padding_dated_report_fields(self):
        self.assertEqual(list(mod.statements("标题\n2024/2/29 7 #N/A 41\n")),
                         [("2024-02-29", ["7","#N/A","41"])])
        with self.assertRaises(ValueError):
            list(mod.statements("2025/2/29 7 1 3"))


if __name__ == "__main__":
    unittest.main()
