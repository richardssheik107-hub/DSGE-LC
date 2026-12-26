from decimal import Decimal as D
import unittest

from scripts.lc_evidence import delivery_transfer as transfer


class DeliveryTransferTests(unittest.TestCase):
    START = dict(refinery=20, trader=16, material_terminal=6)
    END = dict(refinery=17, trader=8, material_terminal=7)
    H = D(24), D(26)

    def stock_bridge(self, weight, aug_month=(D(18), D(19))):
        return transfer.bridge(self.H, aug_month, (D(16), D(18)),
                               self.START, self.END, D(weight), 1)

    def test_merchant_weight_scales_level_and_its_display_error(self):
        self.assertEqual(transfer.outside(self.START, D(0), 1), (D('5.5'), D('6.5')))
        self.assertEqual(transfer.outside(self.START, D(1), 1), (D(21), D(23)))
        self.assertEqual(transfer.outside(self.START, D('.5'), 4), (D(11), D(17)))
        with self.assertRaises(ValueError):
            transfer.outside(self.START, D('1.01'), 1)

    def test_monthly_august_anchor_cancels_from_combined_requirement(self):
        first = self.stock_bridge(1)
        second = self.stock_bridge(1, (D(17), D(21)))
        self.assertEqual(first['combined_accumulation'], (D(11), D(19)))
        self.assertEqual(first['combined_accumulation'], second['combined_accumulation'])
        self.assertNotEqual(first['outside_required_weekly_refinery'],
                            second['outside_required_weekly_refinery'])

    def test_fixed_weight_envelope_includes_intermediate_cases(self):
        ends = [self.stock_bridge(w) for w in (0, 1)]
        envelope = transfer.full_range(ends)
        self.assertEqual(envelope['outside_drawdown'], (D(-2), D(9)))
        for n in range(11):
            inner = self.stock_bridge(D(n) / D(10))
            for k, (low, high) in inner.items():
                self.assertLessEqual(envelope[k][0], low)
                self.assertLessEqual(high, envelope[k][1])

    def test_larger_five_week_drawdown_lowers_required_accumulation(self):
        low = self.stock_bridge(0)['combined_accumulation']
        high = self.stock_bridge(1)['combined_accumulation']
        self.assertLess(high[0], low[0])
        self.assertLess(high[1], low[1])
        self.assertGreater(high[0], 0)

    def test_registered_as_post_hoc(self):
        self.assertEqual(transfer.digest(transfer.DESIGN, True), transfer.PLAN_HASH)
        self.assertIn('Post hoc', transfer.read(transfer.DESIGN)['stage'])


if __name__ == '__main__':
    unittest.main()

