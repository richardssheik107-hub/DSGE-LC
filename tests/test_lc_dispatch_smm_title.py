import unittest
from dataclasses import replace
from datetime import date, timedelta

from scripts.lc_evidence import dispatch_smm_title as smm


def snapshot(day, sector_values, *, retrospective=False, alternate=False, printed=None):
    stamp = date.fromisoformat(day)
    levels = dict(zip(smm.OWNERS, sector_values, strict=True))
    levels["total"] = sum(sector_values)
    returns = {key: None for key in smm.FIELDS} | (printed or {})
    grade = "secondary_retrospective" if retrospective else "secondary_report"
    return smm.Snapshot(stamp, stamp + timedelta(days=1), grade, alternate, levels, returns)


def table_for(day, *, unit="t"):
    return [
        {"date": day, "metric": f"{smm.PREFIX}{key}", "value": str(value), "unit": unit,
         "published": "2026-10-16", "quality": "secondary_report", "source": "synthetic",
         "url": "https://example.com/weekly", "note": "", "reported_weekly_change_t": ""}
        for key, value in zip(smm.FIELDS, (10, 20, 30, 40, 100), strict=True)
    ]


class DispatchSmmTitleTests(unittest.TestCase):
    def test_requires_a_thursday_label_and_physical_tonnes(self):
        good = smm.parse(table_for("2026-10-15"))
        self.assertEqual(len(good), 1)
        self.assertTrue(good[0].closes)
        for data in (table_for("2026-10-14"), table_for("2026-10-15", unit="LCE")):
            with self.assertRaisesRegex(ValueError, "Thursday labels"):
                smm.parse(data)

    def test_sector_fields_cannot_be_duplicated_or_replaced(self):
        rows = table_for("2026-10-15")
        rows[1]["metric"] = rows[0]["metric"]
        with self.assertRaisesRegex(ValueError, "must appear once"):
            smm.parse(rows)

    def test_classification_reversal_differs_from_removing_one_sector(self):
        previous = snapshot("2026-09-03", (20, 20, 20, 20))
        current = snapshot("2026-09-10", (30, 10, 19, 16))
        result = smm.week_pair(previous, current)
        self.assertEqual(result["delta_t"]["total"], -5)
        self.assertEqual(result["category_vs_total"]["upstream"], "opposite")
        self.assertEqual(result["remaining_vs_total"]["upstream"], "same")
        self.assertEqual(result["category_vs_total"]["cathode"], "same")
        self.assertEqual(result["remaining_vs_total"]["cathode"], "opposite")
        self.assertEqual(result["category_vs_total"]["trade"], "unresolved")
        aggregate = smm.aggregate([result], ())
        self.assertEqual(aggregate["comparable_weeks"], 1)
        self.assertEqual(aggregate["category_vs_total"]["weeks_with_any_opposite"], 1)
        self.assertEqual(aggregate["category_vs_total"]["per_category"]["trade"]["unresolved"], 1)

    def test_printed_change_conflict_stays_visible(self):
        previous = snapshot("2026-09-03", (20, 20, 20, 20))
        current = snapshot("2026-09-10", (30, 10, 19, 16),
                           printed={"upstream": 10, "trade": 0, "total": -5})
        result = smm.aggregate([smm.week_pair(previous, current)], ())
        self.assertEqual(result["reported_changes"], {"exact": 2, "conflict": 1, "missing": 2})

    def test_gap_and_unreconciled_snapshot_do_not_generate_weekly_deltas(self):
        first = snapshot("2026-09-03", (20, 20, 20, 20))
        after_gap = snapshot("2026-09-17", (30, 10, 19, 16))
        bad = snapshot("2026-09-24", (30, 10, 19, 16))
        bad = replace(bad, levels=dict(bad.levels, total=bad.levels["total"] + 1))
        result, rows = smm.analyze([first, after_gap, bad])
        self.assertEqual(result["pairs"], {"comparable": 0, "weekly_label_gap": 1, "unreconciled_snapshot": 1})
        self.assertTrue(all("delta_t" not in row for row in rows))

    def test_holiday_and_retrospective_flags_have_separate_window_filters(self):
        a = snapshot("2026-09-24", (20, 20, 20, 20), retrospective=True)
        b = snapshot("2026-10-01", (21, 20, 20, 20))
        c = snapshot("2026-10-08", (22, 20, 20, 20), alternate=True)
        d = snapshot("2026-10-15", (23, 20, 20, 20))
        report, detail = smm.analyze([a, b, c, d])
        self.assertEqual([item["comparable_weeks"] for item in report["selections"].values()],
                         [3, 2, 1])
        self.assertIn("retrospective_endpoint", detail[0]["flags"])
        self.assertIn("holiday_statistical_label", detail[1]["flags"])
        self.assertIn("accepted_alternate_report_reading", detail[2]["flags"])


if __name__ == "__main__":
    unittest.main()
