import unittest
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

from scripts.lc_evidence import dispatch_ore_clock as ore
from scripts.lc_evidence import dispatch_shipping as shipping


STOCK_END = date(2026, 10, 8)
STOCK_START = STOCK_END - ore.WEEK


def point(end, *level, start=None, safe=None, firms=""):
    return ore.Point(start or end, end, end, safe or end, firms,
                     tuple(Decimal(value) for value in level), True)


def stock_pair(day=STOCK_END):
    start = day - ore.WEEK
    port = ore.Change(point(start, "10.0"), point(day, "11.0"), 1)
    trade = ore.Change(point(start, "10.0", "4.0", firms="33"),
                       point(day, "11.0", "6.0", firms="33"), 1)
    return port, trade


def ship_change(end, direction=1):
    previous = end - ore.WEEK
    left = point(previous, "10.0", start=previous - timedelta(days=6))
    right = point(end, "11.0" if direction > 0 else "9.0", start=end - timedelta(days=6))
    return ore.Change(left, right, direction)


def shipment_map(offsets, day=STOCK_END):
    sunday = ore.week_ending(day)
    return {sunday + offset * ore.WEEK:
            ship_change(sunday + offset * ore.WEEK, 1 if offset < 0 else -1)
            for offset in offsets}


class DispatchShippingTests(unittest.TestCase):
    def test_leads_and_future_placebos_share_both_metrics_and_denominator(self):
        changes = {STOCK_END: stock_pair()}
        offsets = shipping.SUPPORTS["both_horizons"]
        calendar, guarded, flow = shipping.matched_weeks(changes, shipment_map(offsets), offsets)
        self.assertEqual(flow["common_stock_weeks"], 1)
        self.assertEqual(calendar, guarded)
        result = shipping.sign_counts(guarded, offsets)
        self.assertEqual(result["weeks"], 1)
        for lag in shipping.LAGS:
            for metric in shipping.METRICS:
                self.assertEqual(result["arms"][f"lead_{lag}w"][metric]["same"], 1)
                self.assertEqual(result["arms"][f"future_{lag}w"][metric]["opposite"], 1)

    def test_missing_future_arm_precludes_scoring_any_arm_on_that_support(self):
        changes = {STOCK_END: stock_pair()}
        calendar, guarded, flow = shipping.matched_weeks(changes, shipment_map((-2,)), (-2, 2))
        self.assertEqual(calendar, guarded)
        self.assertEqual(flow["missing_at_least_one_shipment_change"], 1)
        self.assertEqual(flow["missing_ship_by_arm"], {"lead_2w": 0, "future_2w": 1})
        self.assertEqual(shipping.sign_counts(guarded, (-2, 2)),
                         {"weeks": 0, "status": "no_common_support", "arms": None})

    def test_lead_disclosure_on_first_stock_day_fails_guard_only(self):
        offsets = (-2, 2)
        ships = shipment_map(offsets)
        lead = ore.week_ending(STOCK_END) - 2 * ore.WEEK
        ships[lead] = replace(ships[lead], right=replace(ships[lead].right, safe=STOCK_START))
        calendar, guarded, flow = shipping.matched_weeks({STOCK_END: stock_pair()}, ships, offsets)
        self.assertEqual((len(calendar), len(guarded)), (1, 0))
        self.assertEqual(flow["failed_conservative_disclosure"], 1)

    def test_stock_disclosure_on_first_future_shipping_day_fails_guard(self):
        offsets = (-2, 2)
        ships = shipment_map(offsets)
        future = ships[ore.week_ending(STOCK_END) + 2 * ore.WEEK]
        port, trader = stock_pair()
        port = replace(port, right=replace(port.right, safe=future.left.start))
        calendar, guarded, flow = shipping.matched_weeks({STOCK_END: (port, trader)}, ships, offsets)
        self.assertEqual((len(calendar), len(guarded)), (1, 0))
        self.assertEqual(flow["failed_conservative_disclosure"], 1)

    def test_common_stock_weeks_require_both_statistical_endpoints(self):
        port, trader = stock_pair()
        trader = replace(trader, left=replace(trader.left, end=STOCK_START - timedelta(days=1)))
        self.assertEqual(shipping.same_stock_weeks({STOCK_END: port}, {STOCK_END: trader}), {})

    def test_trade_ratio_uses_rounded_saleable_and_total_and_can_fall_as_both_rise(self):
        self.assertEqual(shipping.ratio_interval(Decimal("100.00"), Decimal("20.00"))[0],
                         Fraction(3999, 20001))
        trade = ore.Change(point(STOCK_START, "10.00", "4.00"),
                           point(STOCK_END, "20.00", "6.00"), 1)
        self.assertEqual(shipping.share_change(trade), -1)
        no_denominator = ore.Change(point(STOCK_START, "0.0", "0.0"), trade.right, 1)
        self.assertEqual(shipping.share_change(no_denominator), 0)

    def test_unresolved_stays_in_common_denominator_with_exact_reason(self):
        offsets = (-2, 2)
        ships = shipment_map(offsets)
        lead = ore.week_ending(STOCK_END) - 2 * ore.WEEK
        ships[lead] = replace(ships[lead], total=0)
        port, trader = stock_pair()
        trader = replace(trader, right=replace(trader.right, level=trader.left.level))
        _, guarded, _ = shipping.matched_weeks({STOCK_END: (port, trader)}, ships, offsets)
        counted = shipping.sign_counts(guarded, offsets)
        self.assertEqual(counted["weeks"], 1)
        lead_result = counted["arms"]["lead_2w"]
        self.assertEqual(lead_result["port_stock"]["shipping_only_unresolved"], 1)
        self.assertEqual(lead_result["trader_saleable_share"]["both_unresolved"], 1)
        self.assertEqual(lead_result["trader_saleable_share"]["unresolved"], 1)


if __name__ == "__main__":
    unittest.main()
