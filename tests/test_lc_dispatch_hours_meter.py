from decimal import Decimal
import unittest

from scripts.lc_evidence import dispatch_hours_meter as meter


def intervals(*pairs):
    return [(Decimal(lo), Decimal(hi)) for lo, hi in pairs]


class MaterialBalanceTests(unittest.TestCase):
    def test_single_month_intersections_cannot_borrow_two_middle_stocks(self):
        s = intervals((10,10), (10,11), (11,11))
        d = intervals((0,0), (0,0))
        self.assertTrue(meter.reaches(s[:2], d[:1], Decimal(1)))
        self.assertTrue(meter.reaches(s[1:], d[1:], Decimal(1)))
        self.assertFalse(meter.reaches(s, d, Decimal(1)))
        self.assertEqual(meter.spans(s, d, Decimal(1))[1], (Decimal(".5"), 0, 2))

    def test_carry_losses_apply_to_stock_in_each_month(self):
        s = intervals((100,100), (99,99), ("98.01","98.01"))
        d = intervals((0,0), (0,0))
        self.assertTrue(meter.reaches(s, d, Decimal(".99")))
        self.assertFalse(meter.reaches(s, d, Decimal(1)))
        self.assertGreater(meter.spans(s, d, Decimal(1))[0][0], 0)

    def test_bounded_trade_includes_zero_and_both_full_flows(self):
        q, m, x, u = intervals((100,101), (17,18), (5,6), (109,110))
        zero, bound, gross = [meter.increment(q,m,x,u,k) for k in meter.TRADES]
        self.assertEqual(bound, (Decimal(-16), Decimal(10)))
        for lo, hi in (zero,gross):
            self.assertLessEqual(bound[0], lo)
            self.assertLessEqual(hi, bound[1])

    def test_shortage_after_maximum_import_needs_extra_inflow(self):
        first = dict(stock=10, stock_h=0)
        last = dict(first, q=(20,0), m=(4,0), x=(3,0))
        a = meter.check([first,last], [(25,0)], Decimal(1), "bounded", True, ["a","b"])
        self.assertEqual(a["sign"], "extra_inflow")
        self.assertEqual(a["minimum_free_adjustment_t"], "1")

    def test_calendar_never_bridges_april_exclusion(self):
        groups = list(meter.make_groups(
            ["2025-02","2025-03","2025-04","2025-05","2025-06"],
            ["2025-03","2025-05","2025-06"], False
        ))
        self.assertNotIn(("original_target", ["2025-02","2025-03","2025-05"]), groups)
        self.assertIn(("original_target", ["2025-04","2025-05","2025-06"]), groups)

    def test_half_width_is_closed(self):
        self.assertTrue(meter.reaches(intervals((10,10), (11,12)),
                                      intervals((0,1)), Decimal(1)))


if __name__ == "__main__":
    unittest.main()

