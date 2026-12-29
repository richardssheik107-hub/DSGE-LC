"""Synthetic checks for the exact #831 same-month interval test."""

from fractions import Fraction
import unittest

from scripts.lc_evidence import dispatch_industry_route_demand as route


def month(name="2026-01", days=31):
    row = {k: "" for k in route.TIMING_FIELDS}
    row.update(month=name, calendar_days=str(days), cpi_mom_pct="0", cpi_mom_half_pp="0")
    for value, half in route.CENTRES.values():
        row.update({value: "100", half: "0"})
    return row


class TestRouteDemand(unittest.TestCase):
    def test_ratio_uses_adverse_endpoints_and_strict_sign(self):
        n = route.interval("200", "3")
        d = route.interval("100", "2")
        self.assertEqual(route.ratio(n, d), (Fraction(197, 102), Fraction(203, 98)))
        self.assertEqual(route.direction((Fraction(1), Fraction(1))), "nonpositive")
        self.assertEqual(route.direction((Fraction(1), Fraction(2))), "uncertain")
        with self.assertRaisesRegex(ValueError, "Positive level"):
            route.interval("3", "3")

    def test_cpi_link_once_and_price_precision_alternatives(self):
        a, b = month(), month("2026-02", 28)
        a.update(cpi_mom_pct="99", cpi_mom_half_pp="20")
        b.update(cpi_mom_pct="0.5", cpi_mom_half_pp="0.05", spot_cny_per_t="100.6",
                 spot_rendered_cny_per_t="101", spot_rendered_half_cny_per_t="1")
        item = route.score(a, b)
        expected = [float(Fraction("100.6") / Fraction("100.55")),
                    float(Fraction("100.6") / Fraction("100.45"))]
        self.assertEqual(item["gross_bounds"]["archive"], expected)
        self.assertEqual(item["signs"]["archive"], "positive")
        self.assertEqual(item["signs"]["display"], "uncertain")
        self.assertEqual(item["gates"],
                         {"archive": "trigger", "display": "uncertain",
                          "price_consensus": "uncertain"})

    def test_daily_production_and_relative_route_are_distinct(self):
        a, b = month(), month("2026-02", 28)
        b.update(cathode_lfp_t="98", cathode_ncm_total_t="110", mysteel_lfp_t="95",
                 spot_cny_per_t="120", spot_rendered_cny_per_t="120", install_lfp_gwh="110")
        item = route.score(a, b)
        self.assertAlmostEqual(item["gross_bounds"]["cathode_lfp"][0], .98 * 31 / 28)
        self.assertEqual(item["signs"]["cathode_relative"], "nonpositive")
        self.assertEqual(item["signs"]["install_relative"], "positive")
        self.assertEqual(item["gates"]["price_consensus"], "trigger")
        self.assertEqual(item["pattern"], "contradiction")

    def test_clear_sources_conflict_and_nontrigger_preserved(self):
        a, b = month(), month("2026-02", 28)
        b.update(mysteel_lfp_t="80", cathode_lfp_t="110", install_lfp_gwh="110")
        conflict = route.score(a, b)
        self.assertEqual(conflict["gates"]["price_consensus"], "source_disagreement")
        self.assertEqual(conflict["pattern"], "both_positive")
        b = month("2026-03", 31)
        flat = route.score(a, b)
        self.assertEqual(flat["gates"]["price_consensus"], "no_trigger")
        report = route.summarize([conflict, flat])
        self.assertEqual(report["changes"], 2)
        self.assertEqual(report["unconditional_pattern"],
                         {"both_positive": 1, "contradiction": 1, "uncertain": 0})
        self.assertEqual(sum(report["triggered_pattern"]["price_consensus"].values()), 0)
        self.assertNotIn("2026", repr(report))

    def test_relative_ratio_precision_moves_flat_now_to_uncertain(self):
        a, b = month(), month("2026-02", 28)
        b.update(cathode_lfp_t="120", cathode_ncm_total_t="120", cathode_lfp_half_t="0.5",
                 install_lfp_gwh="130", spot_cny_per_t="120", spot_rendered_cny_per_t="120")
        item = route.score(a, b)
        self.assertEqual(item["gates"]["price_consensus"], "trigger")
        self.assertEqual(item["pattern"], "uncertain")
        self.assertEqual(item["gross_bounds"]["cathode_relative"],
                         [119.5 / 120, 120.5 / 120])


if __name__ == "__main__":
    unittest.main()
