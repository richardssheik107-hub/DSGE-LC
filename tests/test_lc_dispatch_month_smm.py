import unittest
from datetime import date, timedelta

from scripts.lc_evidence import dispatch_month_smm as monthly
from scripts.lc_evidence import dispatch_smm_title as smm


def snapshot(day, upstream, cathode, *, retrospective=False):
    when = date.fromisoformat(day)
    levels = dict(upstream=upstream, cathode=cathode, trade=20, cells_other=10)
    levels["total"] = sum(levels.values())
    quality = "secondary_retrospective" if retrospective else "secondary_report"
    return smm.Snapshot(when, when + timedelta(days=1), quality, False,
                        levels, dict.fromkeys(smm.FIELDS))


class DispatchMonthSmmTests(unittest.TestCase):
    def test_first_thursday_is_fixed_even_when_the_month_starts_on_thursday(self):
        self.assertEqual(monthly.first_thursday(date(2026, 10, 1)), date(2026, 10, 1))
        self.assertEqual(monthly.first_thursday(date(2026, 8, 1)), date(2026, 8, 6))
        self.assertEqual(len(monthly.calendar_thursdays(date(2026, 12, 1))), 5)

    def test_missing_first_thursday_is_not_replaced_by_an_eligible_other_week(self):
        data = [snapshot("2026-10-08", 40, 30), snapshot("2026-10-15", 30, 40),
                snapshot("2026-10-22", 20, 42)]
        results, weeks = monthly.analyze(data, (date(2026, 10, 1),))
        selected = results["all_adjacent_labels"]
        self.assertEqual(weeks[0]["anchor"], "2026-10-01")
        self.assertEqual(selected["first_paired_support"], {"missing_anchor_snapshot": 1})
        self.assertEqual(selected["other_paired_support"]["eligible"], 1)
        self.assertEqual(selected["status"], "no_common_support")

    def test_next_cathode_change_uses_the_same_upstream_change_and_exact_next_week(self):
        data = [snapshot("2026-11-26", 40, 30), snapshot("2026-12-03", 30, 40),
                snapshot("2026-12-10", 40, 32), snapshot("2026-12-17", 30, 27)]
        results, _ = monthly.analyze(data, (date(2026, 12, 1),))
        first = results["all_adjacent_labels"]["first_thursday"]
        self.assertEqual(first["weeks"], 1)
        self.assertEqual(first["same_week"]["upstream_down_cathode_up"], 1)
        self.assertEqual(first["next_week"]["upstream_down_cathode_up"], 0)
        self.assertEqual(first["next_week"]["other"], 1)
        other = results["all_adjacent_labels"]["other_thursdays"]
        self.assertEqual(other["same_week"]["upstream_up_cathode_down"], 1)

    def test_missing_next_thursday_counts_in_same_week_availability_only(self):
        data = [snapshot("2026-11-26", 40, 30), snapshot("2026-12-03", 30, 40),
                snapshot("2026-12-17", 32, 34)]
        results, _ = monthly.analyze(data, (date(2026, 12, 1),))
        selected = results["all_adjacent_labels"]
        self.assertEqual(selected["first_consecutive_same_week"], 1)
        self.assertEqual(selected["first_paired_support"], {"missing_next_thursday": 1})
        self.assertEqual(selected["first_thursday"]["weeks"], 0)

    def test_holiday_and_retrospective_flags_apply_to_all_three_labels(self):
        data = [snapshot("2026-09-24", 30, 40, retrospective=True),
                snapshot("2026-10-01", 35, 32), snapshot("2026-10-08", 45, 20),
                snapshot("2026-10-15", 40, 32), snapshot("2026-10-22", 45, 30)]
        results, weeks = monthly.analyze(data, (date(2026, 10, 1),))
        self.assertIn("retrospective_endpoint", weeks[0]["flags"])
        self.assertIn("holiday_statistical_label", weeks[0]["flags"])
        self.assertIn("holiday_statistical_label", weeks[1]["flags"])
        self.assertEqual(results["without_retrospective_pair"]["first_paired_support"],
                         {"excluded_retrospective_endpoint": 1})
        self.assertEqual(results["without_retrospective_or_holiday_pairs"]["other_paired_support"]
                         ["excluded_holiday_statistical_label"], 1)

    def test_only_months_with_both_groups_contribute_to_paired_comparisons(self):
        data = [snapshot("2026-11-26", 40, 30), snapshot("2026-12-03", 39, 40),
                snapshot("2026-12-10", 40, 32)]
        results, weeks = monthly.analyze(data, (date(2026, 12, 1),))
        selected = results["all_adjacent_labels"]
        self.assertEqual(selected["first_paired_support"], {"eligible": 1})
        self.assertEqual(selected["matched_months"], 0)
        self.assertEqual(weeks[0]["same_week"], "other")
        self.assertTrue(weeks[0]["same_week_unresolved"])


if __name__ == "__main__":
    unittest.main()
