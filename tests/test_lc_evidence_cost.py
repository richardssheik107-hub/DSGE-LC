"""Synthetic units and timing. Reading the public digest does not exercise a private replay."""

import unittest

from scripts.lc_evidence import cost
from scripts.lc_evidence.record import mapped, months


class CostEvidence(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(months("2023-12", "2024-02"), ["2023-12", "2024-01", "2024-02"])
        with self.assertRaises(ValueError):
            mapped([{"m": 1}, {"m": 1}], "m")

    def test_ore_is_per_lithia_tonne(self):
        observations = {m: [60] for m in months("2023-12", "2024-06")}
        observations["2024-06"] = [60, 180]
        x = cost.six_months(observations, "2024H1", 0)
        self.assertAlmostEqual(x["month_equal"], 70 / 0.06)
        self.assertAlmostEqual(x["day_equal"], 540 / 7 / 0.06)
        self.assertEqual(cost.six_months(observations, "2024H1", 1)["day_equal"], 1000)
        self.assertIsNone(cost.six_months(observations, "2024H1", 3))
        observations.pop("2024-03")
        self.assertIsNone(cost.six_months(observations, "2024H1", 0))

    def test_deflated_break_even(self):
        def obs(m, cpi, ore, other):
            row = {
                "month": m,
                "cpi": cpi,
                "ore": ore,
                "naoh": other,
                "local_acid": 0,
                "ash": 0,
                "flat": 0,
                "acid_flag": "match",
            }
            row.update({k: ore + other for k in cost.NAMES})
            return row

        d = cost.change(obs("2023-12", 1, 1000, 1000), obs("2024-03", 1.1, 1000, 2614.5))
        self.assertEqual(d["span"], 3)
        self.assertAlmostEqual(d["gas_break_even_real_cny_m3"], -1)
        self.assertTrue(d["direction_differs_from_ore"])
        self.assertAlmostEqual(d["nonore_real_cny"], 1514.5)

    def test_hashes_and_disclosures(self):
        a = cost.verify()
        self.assertEqual(a["levels"], 31)
        self.assertEqual(a["adjacent"]["n"], 27)
        self.assertEqual([r["span"] for r in a["longer_gaps"]], [2, 3, 2])
        self.assertEqual(a["adjacent_without_acid_review"], a["adjacent"])
        for k, r in a["procurement"]["cases"].items():
            self.assertEqual(r["changes"], 8)
            self.assertEqual(r["all_adjacent_changes"], 9 if "lag0" in k else 8)
            self.assertLessEqual(
                r["minimum_factor_even_dropping_any_one_level"],
                r["minimum_symmetric_factor_for_constant_link"],
            )


if __name__ == "__main__":
    unittest.main()
