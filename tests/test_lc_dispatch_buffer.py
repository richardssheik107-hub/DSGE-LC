import unittest
from unittest.mock import patch
from fractions import Fraction

from scripts.lc_evidence import dispatch_buffer as buffer


class DispatchBufferTests(unittest.TestCase):
    def test_shared_middle_plant_observation_cannot_be_chosen_twice(self):
        result = buffer.minimum_path([(1, 1), (1, 3), (3, 3)], [(0, 0), (0, 0)])
        self.assertEqual(result["capacity"], 2)
        self.assertEqual(result["opening"], 2)
        self.assertEqual(result["outside"], [2, 0, 0])
        self.assertEqual(result["binding"], {"left": 0, "right": 2, "outside_stock_endpoint": 0})

    def test_capacity_can_bind_at_an_interior_endpoint_when_opening_is_zero(self):
        result = buffer.minimum_path([(1, 3), (1, 1), (3, 3)], [(0, 0), (0, 0)])
        self.assertEqual(result["opening"], 0)
        self.assertEqual(result["capacity"], 2)
        self.assertEqual(result["outside"], [0, 2, 0])
        self.assertEqual(result["binding"], {"left": 1, "right": 2, "outside_stock_endpoint": 1})

    def test_positive_net_flow_can_require_accumulation_but_no_opening_stock(self):
        result = buffer.minimum_path([(1, 1), (1, 1)], [(2, 3)])
        self.assertEqual(result["opening"], 0)
        self.assertEqual(result["capacity"], 2)
        self.assertEqual(result["flow"], [2])
        self.assertEqual(result["outside"], [0, 2])

    def test_arbitrary_display_steps_remain_exact_rationals(self):
        result = buffer.minimum_path([("0.7", "0.8"), ("1.3", "1.4")], [("-0.2", "0.12")])
        self.assertEqual(result["opening"], Fraction(19, 50))
        self.assertEqual(result["capacity"], Fraction(19, 50))
        self.assertEqual(result["flow"], [Fraction(3, 25)])

    def test_wider_bands_cannot_increase_lower_bounds(self):
        narrow = buffer.minimum_path([(2, 2), (4, 4), (1, 1)], [(0, 0), (0, 0)])
        wide = buffer.minimum_path([(1, 3), (3, 5), (0, 2)], [(-1, 1), (-1, 1)])
        self.assertLess(wide["opening"], narrow["opening"])
        self.assertLess(wide["capacity"], narrow["capacity"])
        self.assertEqual(wide["outside"], [0, 0, 0])

    def test_calendar_segments_do_not_bridge_a_missing_month(self):
        self.assertEqual(buffer.split_calendar(["2026-04", "2025-12", "2026-01", "2026-03"]),
                         [["2025-12", "2026-01"], ["2026-03", "2026-04"]])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            buffer.split_calendar(["2026-01", "2026-01"])

    def test_conflicting_adjacent_plant_observations_are_rejected(self):
        d = buffer.gap.D
        measurements = {
            "2026-01": dict(q=(d(10), d("0.5")), i0=(d(6), d("0.5")), i=(d(7), d("0.5"))),
            "2026-02": dict(q=(d(10), d("0.5")), i0=(d(7), d("1.5")), i=(d(8), d("0.5"))),
        }
        uses = {"2026-01": dict(value=8, half="0.5")}
        imports = {"2026-01": dict(main=2, check=3, main_half="0.5", check_half="0.5")}
        with self.assertRaisesRegex(ValueError, "shared plant stock endpoint"):
            buffer.segment(["2026-01", "2026-02"], measurements, uses, imports, 1)


    def test_strict_and_market_are_checked_in_their_distinct_receipt_fields(self):
        dates = ("2026-01", "2026-02")
        d = buffer.gap.D
        measurements = {day: dict(q=(d(10), d("0.5")), i0=(d(6), d("0.5")), i=(d(6), d("0.5")))
                        for day in dates}
        uses = {day: dict(value=8, half="0.5") for day in dates}
        trade = {day: dict(main=2, check=2, main_half="0.5", check_half="0.5", conflict=False)
                 for day in dates}
        evidence = {day: dict(strict=True, original=day == dates[0], remaining="positive") for day in dates}
        source = {"remaining": [2, 0, 0], "market": {"remaining": [1, 0, 0]}}
        report = dict(order=["positive", "negative", "crosses_zero"], results={"outer1": source, "outer4": source})
        with patch.object(buffer, "AREAS", {"strict": 2, "571_overlap": 1}), patch.object(
            buffer.gap, "comparison", return_value=evidence
        ):
            results = buffer.calculate(measurements, uses, trade, report)
        self.assertEqual(results["1"]["strict"]["segments"][0]["months"], list(dates))
        self.assertEqual(results["1"]["571_overlap"]["segments"][0]["months"], list(dates[:1]))


if __name__ == "__main__":
    unittest.main()
