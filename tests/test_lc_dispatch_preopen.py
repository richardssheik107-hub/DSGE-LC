import unittest
from datetime import date

from scripts.lc_evidence.dispatch_preopen import (
    Observation,
    Window,
    aggregate,
    cost_pairs,
    cost_transition,
    latest_window,
    outcomes,
)


def point(day, *, start=None, safe=None, verified=None, screened=True, archived=True, sample=""):
    end = date.fromisoformat(day)
    return Observation(
        date.fromisoformat(start) if start else end,
        end,
        date.fromisoformat(safe) if safe else end,
        date.fromisoformat(verified) if verified else None,
        screened,
        archived,
        sample,
    )


class DispatchPreopenTests(unittest.TestCase):
    cutoff = date(2026, 11, 1)
    tier = "all_verified_bodies"

    def test_later_evidence_can_remove_a_cost_window(self):
        earlier = point("2026-10-08")
        middle = point("2026-10-15")
        unverified_source = point("2026-10-22", screened=False, archived=False)
        later = point("2026-10-29", archived=False)
        old = latest_window([earlier, middle, unverified_source], self.cutoff, self.tier, "cost")
        current = latest_window([earlier, middle, unverified_source, later], self.cutoff, self.tier, "cost")
        self.assertEqual((old.status, current.status),
                         ("eligible", "latest_two_dates_not_seven_days_apart"))
        self.assertEqual(current.endpoints, (middle.end, later.end))
        self.assertEqual(cost_transition(old, current), "lost_adjacent_window_after_newer_pair_qualified")

    def test_release_on_first_day_does_not_qualify(self):
        rows = [
            point("2026-10-15", safe="2026-10-16"),
            point("2026-10-22", safe="2026-11-01"),
            point("2026-09-29"),
            point("2026-11-01"),
        ]
        window = latest_window(rows, self.cutoff, self.tier, "cost")
        self.assertEqual(window, Window("insufficient_released_before_open"))

    def test_archive_body_and_verified_visibility_are_separate(self):
        rows = [
            point("2026-10-15", verified="2026-10-16"),
            point("2026-10-22", verified="2026-11-01", archived=False),
        ]
        self.assertEqual(latest_window(rows, self.cutoff, self.tier, "cost").status, "eligible")
        self.assertEqual(latest_window(rows, self.cutoff, "archived_body", "cost").status,
                         "insufficient_qualified_prior_rows")
        self.assertEqual(latest_window(rows, self.cutoff, "verified_first_visibility", "cost").status,
                         "first_visibility_not_verified_before_open")

    def test_cost_pairs_need_both_routes_and_use_the_later_clock(self):
        single = point("2026-10-15")
        a = point("2026-10-22", safe="2026-10-23", verified="2026-10-30")
        b = point("2026-10-22", safe="2026-10-27", archived=False)
        paired = cost_pairs({single.end: {"a": single}, a.end: {"a": a, "b": b}})
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0].safe_day, b.safe_day)
        self.assertFalse(paired[0].archived_body)
        self.assertIsNone(paired[0].verified_day)

    def test_stock_change_requires_an_unchanged_trader_sample(self):
        rows = [point("2026-10-15", sample="32"), point("2026-10-22", sample="33")]
        self.assertEqual(latest_window(rows, self.cutoff, self.tier, "trader").status,
                         "trader_sample_size_differs_or_missing")
        self.assertEqual(latest_window(rows, self.cutoff, self.tier, "port").status, "eligible")

    def test_shipping_intervals_must_be_wholly_inside_and_contiguous(self):
        a = point("2026-10-14", start="2026-10-08")
        b = point("2026-10-21", start="2026-10-15")
        cross_month = point("2026-10-05", start="2026-09-29")
        overlapping = point("2026-10-20", start="2026-10-14")
        self.assertEqual(latest_window([a, b], self.cutoff, self.tier, "shipping").status,
                         "eligible")
        self.assertEqual(latest_window([a, cross_month], self.cutoff, self.tier, "shipping").status,
                         "insufficient_qualified_prior_rows")
        self.assertEqual(latest_window([a, overlapping], self.cutoff, self.tier, "shipping").status,
                         "latest_shipping_periods_not_contiguous")

    def test_joint_stock_summary_contains_only_status_counts(self):
        series = {
            "trader": [point("2026-10-01", sample="33"), point("2026-10-08", sample="33")],
            "port": [point("2026-10-08"), point("2026-10-15")],
        }
        result = aggregate(outcomes(series, [self.cutoff]))[self.tier]
        self.assertEqual(result, {"trader": {"eligible": 1}, "port": {"eligible": 1},
                                  "shared_port_and_trader": {"different_date_pairs": 1}})


if __name__ == "__main__":
    unittest.main()
