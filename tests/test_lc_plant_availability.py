"""No licensed panel required. Source and private survey reruns are separate."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import plant_availability as pa


class TestPlantAvailability(unittest.TestCase):
    def test_calendar_and_censoring(self):
        self.assertEqual(pa.days("2024-02"), 29)
        self.assertEqual(pa.availability("2024-07")["jh_off_days_min_if_no_restart"], 0)
        self.assertEqual(pa.availability("2024-07")["jh_off_days_max_if_no_restart"], 31)
        self.assertEqual(pa.availability("2024-08")["jh_off_days_min_if_no_restart"], 31)
        self.assertEqual(pa.availability("2025-06")["dea_days_from_qualified"], 0)
        self.assertEqual(pa.availability("2025-07")["dea_days_from_qualified"], 1)
        self.assertEqual(pa.availability("2025-10")["dea_days_from_rated"], 6)
        self.assertEqual(sum(pa.availability(m)["dea_days_from_rated"] for m in pa.MONTHS), 0)
        self.assertIsNone(pa.PLAN["stop_day"])

    def test_unknown_and_known_closing(self):
        self.assertEqual(pa.ledger(2025, 0)["residual_t"], 0)
        self.assertEqual(pa.ledger(2024, 0)["net_other_uses_t"], [0, 400])
        self.assertEqual(pa.ledger(2024, 3, 100)["net_other_uses_t"][0], 10400)
        ore = pa.ledger(2025, 3)
        self.assertNotIn("residual_t", ore)
        self.assertTrue(ore["closing_missing"])
        self.assertEqual(ore["stock_plus_other_uses_t"], [15650, 15950])
        self.assertEqual(pa.corporate()["loss_minus_judged_principal_yuan"], 240)

    def test_synthetic_step_and_unknown_day(self):
        # At 500/day background and 100/day site, ten days in July are feasible.
        result = pa.stop(600 * 30, 500 * 31 + 10 * 100, 500 * 31)
        lo, hi = result["equivalent_july_active_days"]
        self.assertLess(lo, 10)
        self.assertGreater(hi, 10)
        self.assertAlmostEqual(lo, 990 / ((18000 + 5) / 30 - (15500 + 5) / 31))
        with self.assertRaises(ValueError):
            pa.stop(1000, 1200, 1500)

    def test_synthetic_growth_and_fixed_baseline(self):
        result = pa.commissioning(6000, 7000, 9000, 9800)
        self.assertAlmostEqual(result["design_scale_july_one_day"],
                               15000 / 365 / (6995 - 6005 * 31 / 30))
        wide = result["conditional_envelopes"]["all_year_wide"]
        self.assertAlmostEqual(wide["share_aug"], 9800 / 1990)
        self.assertAlmostEqual(wide["share_aug_sep"], 9800 / (18790 - 7005 * 61 / 31))
        with self.assertRaises(ValueError):
            pa.commissioning(6000, 7000, 6999, 9000)

    def test_control_daily_rates(self):
        panel = {"2024-06": {"sc_t": 300, "sc_pct": 20},
                 "2024-07": {"sc_t": 310, "sc_pct": 20}}
        q = pa.seasonal(panel, "sc", 2024, 6, 7)
        self.assertLess(q["daily_change"][0], 0)
        self.assertGreater(q["daily_change"][1], 0)
        self.assertEqual(q["utilization_change_pp"], [-1, 1])

    def test_missing_anchors_and_tamper(self):
        pa.sources.confirm("测 试", "fixture", 0, ["测试"])
        with self.assertRaises(ValueError):
            pa.sources.confirm("测 试", "fixture", 0, ["测试2"])
        proof = pa.validate(pa.read(pa.OUT))
        for section, key in [("plan", "stop_day"), ("company", "ledgers"),
                             ("sha256_lf", "scripts/lc_evidence/plant_availability.py")]:
            changed = deepcopy(proof)
            changed[section][key] = "changed"
            with self.assertRaises(ValueError):
                pa.validate(changed)


if __name__ == "__main__":
    unittest.main()
