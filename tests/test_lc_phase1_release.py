"""Public snapshot invariants plus adverse timing and observation tests."""
import unittest
from copy import deepcopy

from scripts.lc_evidence import phase1_panel as p
from scripts.lc_evidence.record import VERIFY, check_hashes, digest, read, rows

RECEIPT = VERIFY / "lc_evidence_phase1_20261217.json"


class TimingTests(unittest.TestCase):
    def test_do_not_bridge_or_wrap(self):
        days = ["2024-03-11", "", "2024-05-15", "2024-06-15"]
        when = "2024-06-15"
        self.assertEqual(p.pair_flags(days, -1, when, True), (False, False))
        self.assertEqual(p.pair_flags(days, 0, when), (True, False))
        self.assertEqual(p.pair_flags(days, 1, when), (False, False))
        self.assertEqual(p.pair_flags(days, 2, when), (True, False))
        self.assertEqual(p.pair_flags(days, 3, when), (False, False))
        self.assertEqual(p.pair_flags(days, 3, when, True), (True, True))

    def test_timing_rejects_late_prior_end_and_reversed_dates(self):
        self.assertEqual(p.pair_flags(["2025-06-11", "2025-06-08"], 1, "2025-06-10"), (True, False))
        self.assertFalse(p.available("", "2025-06-10", True))
        with self.assertRaises(ValueError):
            p.available("2025-02-30", "2025-03-03")
        for rows_ in ([{"month":"x"}, {"month":"x"}], [{"month":"y"}, {"month":"x"}]):
            with self.assertRaises(ValueError):
                p.series(rows_, ["x","y"])

    def test_dates_not_target_values_determine_inputs(self):
        key = "2024-04"
        cut = dict(method="10th", scenario="quote", month=key, day="2024-04-15",
                   prev_growth=True, prev_level=False, target_unreleased=True, last_published_month="2024-03")
        quote = dict(method="10th", month=key, date=cut["day"], status="matched", contract="example",
                     days=31, spot=10, close=11, settle=9)
        reports = {"2024-03": dict(published_at="2024-04-08", first_mom_pct=2, first_t=None),
                   key: dict(published_at="2024-05-06", first_mom_pct=4, first_t=12, source_url="test")}
        def build():
            return p.split_predictors([cut], reports, [quote])
        known, unchecked, future = build()
        self.assertFalse(unchecked[0]["same_day_order_verified"])
        self.assertNotIn("spot", known[0])
        self.assertIsNone(known[0]["prior_t"])
        reports[key].update(first_mom_pct=-3, first_t=7)
        self.assertEqual((known, unchecked), build()[:2])
        self.assertNotEqual(future, build()[2])
        reports[key]["published_at"] = cut["day"]
        with self.assertRaises(ValueError):
            build()
        reports[key]["published_at"] = "2024-05-06"
        reports["2024-03"]["published_at"] = cut["day"]
        with self.assertRaises(ValueError):
            build()

    def test_paired_month_end_excludes_released_target(self):
        cuts = []
        for t, eligible in [("2024-03",True), ("2024-04",False)]:
            for idx, scenario in enumerate(p.ASOF):
                cuts.append(dict(method="10th", month=t, scenario=scenario, cutoff=t+"-30",
                                 target_unreleased=eligible or idx<2, target_release="2024-04-28",
                                 day=t+"-15", M1_possible=idx>=1, dM1_possible=idx==2))
        self.assertEqual([r["month"] for r in p.asof_change(cuts) if r["added"]], ["2024-03"])
        different = deepcopy(cuts)
        different[0]["dM1_possible"] = True
        with self.assertRaises(ValueError):
            p.asof_change(different)


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = read(RECEIPT)

    def test_sources_and_dictionary(self):
        r = self.info
        check_hashes(r, p.files())
        field_file = VERIFY / "lc_phase1_fields_20261217.csv"
        self.assertEqual(digest(field_file, True), r["local_sha256"]["字段字典.csv"])
        fields = rows(field_file)
        self.assertEqual(len(fields), r["private_rows"]["字段字典.csv"])
        self.assertEqual(len(set((x["工作表"], x["字段"]) for x in fields)), len(fields))
        for x in fields:
            self.assertLessEqual(int(x["非空行"]), int(x["总行数"]))
            self.assertEqual(int(x["总行数"]), r["private_rows"][x["工作表"] + ".csv"])
        self.assertFalse(any(r[k] for k in ("fitted", "forecast_evaluated", "full_realtime_inputs")))

    def test_panel(self):
        s = self.info["panels"]
        self.assertEqual((s["route_levels"], s["route_changes"], s["cost_levels"], s["cost_changes"]),
                         (33, 32, 31, 27))
        self.assertEqual(s["national_vs_route"], ["2023-03", "2023-08", "2024-07"])
        self.assertEqual(s["no_common_report"], ["2023-10"])
        self.assertEqual([(r["n"], r["with_quote"], r["same_selected_report"]) for r in s["samples"]],
                         [(26,16,25), (23,14,22), (20,12,19), (17,10,16)])
        self.assertEqual(s["core_coverage"]["monthly_spot"], 69)
        self.assertEqual(s["core_coverage"]["original_value_verified"], 0)

    def test_clock_comparisons(self):
        s = self.info["panels"]
        groups = s["cutoffs"]["10th"]
        self.assertEqual(s["min_median_max"]["days_to_release"], [11,21,32])
        for name, want in (("all_quote", (21,21,9,8)), ("late_only_month_end", (19,19,9,8))):
            self.assertEqual(tuple(groups[name][k] for k in ("n","prev_growth","prev_level","target_has_level")), want)
        self.assertEqual([groups["late_only_"+k]["dM1_possible"] for k in p.ASOF], [2,4,13])
        self.assertEqual(s["added_at_month_end"], 11)
        for method in s["cutoffs"].values():
            for label, row in method.items():
                self.assertFalse(row["full_cost_certified"] or row["current_route"])
                # TH2406 was issued on June 26 and covered May, after both June quote dates.
                self.assertEqual(row["prev_route"], int(label.endswith("month_end")))
                for lag in range(4):
                    self.assertLessEqual(row[f"dM{lag}_possible"], row[f"M{lag}_possible"])

    def test_contract_and_vintage_checks(self):
        c, v = self.info["contracts"], self.info["vintages"]
        self.assertEqual((c["matched"], c["expected"], c["distinct_contract_dates"]), (41,42,39))
        self.assertFalse(c["option_overlap"] or c["exchange_history_verified"] or c["release_time_of_quotes_verified"])
        five = c["five_minute"]
        self.assertEqual(five["contract_days"], five["any_difference"] + five["all_ohlcv_match"])
        self.assertEqual((five["any_difference"], five["fixed_distinct_differences"]), (60, 0))
        self.assertEqual([r["contract"] for r in c["flips"]], ["LC2404","LC2408"])
        self.assertEqual(v["denominator_only_flips"], ["2024-07"])
        self.assertEqual(v["implied_base_conflicts"], ["2023-04","2023-05"])
        self.assertEqual(v["first_levels"] + v["level_missing"], v["first_rates"])


if __name__ == "__main__":
    unittest.main()
