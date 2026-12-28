"""Portable data-contract checks, with synthetic values only."""
import math
import unittest

from scripts.lc_evidence import joint_window as jw


class TestJointWindow(unittest.TestCase):
    def test_portable_coverage(self):
        a = jw.public()
        self.assertEqual((a["source_files"], a["original_levels"], a["extended_levels"]), (57, 26, 30))
        self.assertEqual((a["extended_changes"], a["steel_plan_actual"]), (29, 34))
        self.assertEqual((a["frozen_targets"], a["adjacent_if_admitted"]), (22, 25))
        self.assertEqual((a["parallel_changes"], a["same_source_secondary_changes"]), (5, 4))
        self.assertEqual(a["different_front"], 4)
        self.assertFalse(a["model_rerun"])

    def test_cannot_splice_or_reclassify(self):
        for i, field, value in [(30, "book", "1"), (31, "th_primary", "1"),
                                (30, "hc_contiguous_change", "1"), (15, "target", "frozen"),
                                (4, "sample_note", ""), (0, "core_change", "1")]:
            t = jw.rows(jw.CAT / "coverage.csv")
            t[i][field] = value
            with self.assertRaises(ValueError):
                jw.summary(t)

    def test_union_and_year_boundary(self):
        days = [f"2025-12-{i:02}" for i in range(1, 12)]
        r = jw.quote("2025-12", days + days[1:], {"LC2601": {
            days[9]: {"l": "2", "h": "8", "c": "4", "s": "5"}}})
        self.assertEqual((r["day"], r["contract"]), (days[9], "LC2601"))

    def test_conservative_clock(self):
        s = {"2024-01": {"conservative_day": "2024-03-04"},
             "2024-02": {"conservative_day": "2024-03-20"}}
        self.assertEqual(jw.before(s, "2024-03", "2024-03-04"), "")
        self.assertEqual(jw.before(s, "2024-03", "2024-03-05"), "2024-01")
        self.assertEqual(jw.root_month(jw.ALL.index("2026-03"), "2026-03-01",
                                       {"2026-01": {"stock_release": "2026-03-04"}}),
                         ("2025-12", "2026-01"))
        with self.assertRaises(ValueError):
            jw.root_month(1, "2024-02-01", s)

    def test_first_observation_price_and_basis(self):
        prior = dict(spot=10, cpi=1, q=10, mysteel=9)
        r = dict(spot=12, cpi=1.2, q=20, mysteel=3, close=6, settle=12)
        self.assertEqual(jw.measures(r, None)["dq"], "")
        m = jw.measures(r, prior)
        self.assertAlmostEqual(m["dp"], 0)
        self.assertAlmostEqual(m["basis"], -math.log(2))
        self.assertEqual(m["basis_settle"], 0)
        self.assertAlmostEqual(m["dq"], math.log(2))
        self.assertAlmostEqual(m["di"], -math.log(3))

    def test_no_grade_substitution(self):
        with self.assertRaises(ValueError):
            jw.check_th("2026/8/31 100 1 2 70 30", "2026-08", 1, [70, 30, 0, 0], 100)


if __name__ == "__main__":
    unittest.main()
