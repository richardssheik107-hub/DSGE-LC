import copy
import unittest

from scripts.lc_evidence import procurement_clock as c


class TestProcurementClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = c.validate(c.read(c.OUT))
        cls.info = cls.record["input"]
        cls.results = cls.record["summary"]

    def test_leap_day_and_conflicting_quarter(self):
        z = self.results["plant"]
        self.assertEqual(z["q1_contract_calendar_counts"], [{"2": 1, "1": 31}, {"1": 31}])
        self.assertEqual(z["q1_possible_arrival_counts"]["0"], 2)
        self.assertEqual(z["q2_literal_contract_counts"], {})
        self.assertEqual(z["rank_minus_exact_t"], [-2, -1, 3])
        self.assertIsNone(z["linked_arrival"])
        self.assertIsNone(z["award"])

    def test_not_every_entry_is_an_order(self):
        events = c.timeline(self.info)
        posted = [x for x in events if x["event"] == "provisional_entry"]
        self.assertEqual(len(posted), 8)
        self.assertTrue(all(x["value"] == "" for x in posted))
        self.assertEqual(self.results["ledger"]["last_entry_to_last_payment_days"], 3)
        self.assertEqual(self.results["ledger"]["funds_to_signed_days"], 4)

    def test_ledger_extrema(self):
        bounds = self.results["ledger"]["amount_matching"]
        self.assertEqual(bounds["prepaid_only"]["prior_wan"], [1186.28, 1476.60])
        self.assertEqual(bounds["post_entry_allowed"]["prior_wan"], [1071.38, 1476.60])
        self.assertLess(bounds["post_entry_allowed"]["signed_gap_days"][0], 0)
        self.assertGreater(bounds["prepaid_only"]["signed_gap_days"][0], 0)
        paid = [["2023-12-31", 5], ["2024-01-12", 5]]
        receipts = ["2024-01-02"]
        with self.assertRaises(ValueError):
            c.ledger_bounds(paid, receipts, 6, True)
        self.assertEqual(c.ledger_bounds(paid, receipts, 6, False)["prior_wan"], [1, 5])

    def test_contract_before_receipts_is_conditional(self):
        q = self.results["quantity"]
        self.assertEqual(q["updated_cap_test"], c.limits(400, 3400, 300, 9))
        self.assertEqual(q["updated_cap_test"]["shortfall_t"], 300)
        self.assertEqual(c.limits(400, 3400, 350, 9)["shortfall_t"], 0)
        self.assertEqual(q["old_remainder_plus_actual_t"], 3400)
        self.assertEqual(q["signatures_in_notice_window"], 3)
        self.assertEqual(q["months_with_signature"], 4)
        self.assertEqual(q["q1_amount_residual_wan"], 183.1)
        self.assertEqual({w["days_after_latest"] for w in q["benchmark_if_both_clauses"]}, {25, 26})

    def test_coverage_can_reverse_direction(self):
        z = self.results["route"]
        self.assertEqual(z["direct_change_t"], 851.8)
        self.assertEqual(z["combined_change_t"], -360.2)
        self.assertEqual(z["combined_grade_changes_t"], [-6.5, -328.5, -25.2])
        self.assertAlmostEqual(z["transfer_fraction_for_zero"], 851.8/1212)
        self.assertEqual(z["original_minus_direct_and_transfer_t"], 15.2)
        self.assertLess(z["one_sided_gap_upper_change_t"], 0)
        self.assertEqual(z["self_pickup_pct"], 12.5)
        self.assertEqual(z["financed_fill_pct"], 65.6)
        self.assertEqual(z["hypothetical_dec_completion_entry_counts"], {"0": [6, 6], "1": [6, 5], "7": [3, 3]})
        lower, _, upper = z["total_receipts_ratio_for_equal_locked"]
        self.assertLess(lower, 97.08/76.4)
        self.assertGreater(upper, 97.08/76.4)

    def test_tampering_detected(self):
        for key in ("rolling", "agreement", "plant"):
            data = copy.deepcopy(self.record)
            r = data["input"][key]
            if key == "rolling":
                r["pickup_t"] += 1
            elif key == "agreement":
                r["offset"][0][2] += .01
            else:
                r["second"]["expected"] += 1
            with self.assertRaises(ValueError):
                c.validate(data)


if __name__ == "__main__":
    unittest.main()
